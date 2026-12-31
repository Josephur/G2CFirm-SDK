// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use g2cf_proto::mme_indirect::{
    COMPACT_MAX_RUNS, COMPACT_PASSTHROUGH, COMPACT_RUN_BYTES, COMPACT_SLOT_BYTES,
    CTRL_FLAG_COMPACT_BUCKETS, CTRL_FLAG_RESET_ON_DISPATCH_ECB, CTRL_FLAG_WAIT_VIRT_TPC_SOB,
    G2cfMmeCompactRun, G2cfMmeCtrlV1, MODE_BUCKET_V2, validate_compact_runs_with_caps,
    validate_ctrl_config,
};

mod dataflow;
mod live;
use live::{Ancestors, Live, lowest_first};

const MAX_NODES: usize = (RING - 256) / 56;
pub(super) const MAX_WINDOWED_NODES: usize = 4096;

// A long joined schedule may contain more than 4096 individual matrix
// tiles. Bound its ancestor bitset to 8 MiB. Local graph limits stay put.
fn window_limit(nodes: &[Node]) -> usize {
    if nodes.iter().any(|n| matches!(n.op,Operation::ExternalSignal(_) | Operation::ExternalWait(_))) {
        8192
    } else { MAX_WINDOWED_NODES }
}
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
    // Raw byte-preserving RDMA transfer (ExternalSignal / ExternalWait).
    // Matches any dense producer/consumer element format on exact byte coverage.
    pub(crate) raw_bytes: bool,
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
    pub(super) exchange_sigs: Vec<(u8, [u8; 3])>,
    pub(super) two_in_flight: bool,
    pub(super) sram_footprint: SramFootprint,
}

pub(super) fn axes(dims: impl IntoIterator<Item = (u32, u32)>) -> Vec<(u32, u32)> {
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
        Operation::Tpc(_)
        | Operation::CompactMme(_)
        | Operation::Edma(_)
        | Operation::ExternalSignal(_)
        | Operation::ExternalWait(_) => (0, 0),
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
                    raw_bytes: false,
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
            let rows = t.logical_slots() * t.rows();
            return Ok(vec![
                Access {
                    span: a,
                    write: false,
                    kind,
                    dense: rows == 1 || lda == t.k(),
                    axes: axes([(t.k(), 1), (rows, lda)]),
                    raw_bytes: false,
                },
                Access {
                    span: b,
                    write: false,
                    kind,
                    dense: b_dense,
                    axes: axes([(b_width, 1), (b_rows, ldb), (t.count(), b_stride_elems)]),
                    raw_bytes: false,
                },
                Access {
                    span: routes,
                    write: false,
                    kind: Element::U32,
                    dense: true,
                    axes: axes([(t.slots(), 1)]),
                    raw_bytes: false,
                },
                Access {
                    span: c,
                    write: true,
                    kind: t.output_element(),
                    dense: rows == 1 || ldc == t.n(),
                    axes: axes([(t.n(), 1), (rows, ldc)]),
                    raw_bytes: false,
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
                        raw_bytes: false,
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
                        raw_bytes: false,
                    })
                })
                .collect();
        }
        Operation::ExternalSignal(s) => {
            let mut out = Vec::with_capacity(s.reads.len() + usize::from(s.timestamp.is_some()));
            for &span in &s.reads {
                if !buffers.iter().any(|b| b.contains(span)) {
                    return Err(PacketError::Address);
                }
                let len = u32::try_from(span.bytes()).map_err(|_| PacketError::Length)?;
                let addr = span.address();
                let ok_hbm =
                    g2cf_proto::network::wtd::safe_hbm_pool(addr as u32, (addr >> 32) as u32, len);
                let ok_sram = g2cf_proto::network::wtd::safe_sram_pool(addr as u32, len)
                    && (addr >> 32) == 0x1000_ffff;
                if !ok_hbm && !ok_sram {
                    return Err(PacketError::Exchange(ExchangeError::BadBufferSpan));
                }
                out.push(Access {
                    span,
                    write: false,
                    kind: Element::U8,
                    dense: true,
                    axes: vec![],
                    raw_bytes: true,
                });
            }
            if let Some(ts) = s.timestamp {
                if !buffers.iter().any(|b| b.contains(ts))
                    || !ts.address().is_multiple_of(128)
                    || ts.bytes() < 8
                    || !g2cf_proto::network::wtd::safe_hbm_pool(
                        ts.address() as u32, (ts.address() >> 32) as u32, 16)
                    || out.iter().any(|a| a.span.overlaps(ts))
                {
                    return Err(PacketError::Address);
                }
                out.push(Access {
                    span: ts,
                    write: true,
                    kind: Element::U32,
                    dense: true,
                    axes: vec![],
                    raw_bytes: false,
                });
            }
            return Ok(out);
        }
        Operation::ExternalWait(w) => {
            if !w.waiter.is_supported_v1() {
                return Err(PacketError::Exchange(ExchangeError::UnsupportedWaiter(
                    w.waiter,
                )));
            }
            let mut out = Vec::with_capacity(w.writes.len() + usize::from(w.timestamp.is_some()));
            for &span in &w.writes {
                if !buffers.iter().any(|b| b.contains(span)) {
                    return Err(PacketError::Address);
                }
                let len = u32::try_from(span.bytes()).map_err(|_| PacketError::Length)?;
                let addr = span.address();
                let ok_hbm =
                    g2cf_proto::network::wtd::safe_hbm_pool(addr as u32, (addr >> 32) as u32, len);
                let ok_sram = g2cf_proto::network::wtd::safe_sram_pool(addr as u32, len)
                    && (addr >> 32) == 0x1000_ffff;
                if !ok_hbm && !ok_sram {
                    return Err(PacketError::Exchange(ExchangeError::BadBufferSpan));
                }
                out.push(Access {
                    span,
                    write: true,
                    kind: Element::U8,
                    dense: true,
                    axes: vec![],
                    raw_bytes: true,
                });
            }
            if let Some(ts) = w.timestamp {
                if !buffers.iter().any(|b| b.contains(ts))
                    || !ts.address().is_multiple_of(128)
                    || ts.bytes() < 8
                    || !g2cf_proto::network::wtd::safe_hbm_pool(
                        ts.address() as u32, (ts.address() >> 32) as u32, 16)
                    || out.iter().any(|a| a.span.overlaps(ts))
                {
                    return Err(PacketError::Address);
                }
                out.push(Access {
                    span: ts,
                    write: true,
                    kind: Element::U32,
                    dense: true,
                    axes: vec![],
                    raw_bytes: false,
                });
            }
            return Ok(out);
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
    let halves = match op {
        Operation::Fp32(g) => g.is_diagonal_halves() && layout == BLayout::Kn,
        _ => false,
    };
    let mut views: Vec<Access> = [a, b, (m, n)]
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
                raw_bytes: false,
            })
        })
        .collect::<Result<_>>()?;
    if halves {
        // Only the two blocks on the diagonal are stored. C is dense, so
        // the second one starts half the rows and half a row later.
        let c = views.pop().ok_or(PacketError::Address)?;
        let (rows, cols) = (m / 2, n / 2);
        let elements = u64::from(rows - 1) * u64::from(n) + u64::from(cols);
        for block in 0..2 {
            let first = block * (u64::from(rows) * u64::from(n) + u64::from(cols));
            views.push(Access {
                span: c
                    .span
                    .subspan(first * c.kind.bytes(), elements * c.kind.bytes())
                    .map_err(|_| PacketError::Address)?,
                dense: rows == 1,
                axes: axes([(cols, 1), (rows, n)]),
                ..c
            });
        }
    }
    Ok(views)
}

/// A native FP32 batch that adds to its initialized output.
pub(super) fn updates_output(op: &Operation) -> bool {
    matches!(op, Operation::DenseF32(g) if g.adds_to_output())
}

// The destination of an output update must lie inside a single earlier
// dense FP32 store in the same graph, its seed. Nothing else may overlap
// it yet: no reader of the seed, no other seed (a recomposed region) and
// no earlier update. Disjoint updates can slice one seed. Returns the seed.
fn check_seed(v: &Access, live: &Live<'_>) -> Result<usize> {
    let mut hits = live.overlapping(v.span);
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
    Ok(id)
}

/// Every declared reuse span must lie inside one caller-owned data buffer.
pub(super) fn check_reuse_spans(reuse: &[Span], buffers: &[Span]) -> Result<()> {
    if !reuse.iter().all(|r| buffers.iter().any(|b| b.contains(*r))) {
        return Err(PacketError::Address);
    }
    Ok(())
}

/// Compact MME trains may read `A` or `B` from a declared reuse span once
/// ordered after the writer, but cannot place output `C` or route words in a
/// reused span (zero-row `NULL_DESC` skips and clipped heights cannot guarantee
/// a complete overwrite, and route lines/early-end/passthrough zeros require
/// immutable route storage). Routed FP32 products (`CompactTrain::from_fp32`)
/// are refused whenever any operand overlaps a reused span.
pub(super) fn check_reuse_op(op: &Operation, reuse: &[Span]) -> Result<()> {
    if reuse.is_empty() {
        return Ok(());
    }
    let Operation::CompactMme(t) = op else {
        return Ok(());
    };
    let overlaps = |span: Span| reuse.iter().any(|r| r.overlaps(span));
    if t.product().is_some()
        && [t.a(), t.b_accessed(), t.c(), t.routes()]
            .into_iter()
            .any(overlaps)
    {
        return Err(PacketError::RoutedReuse);
    }
    if overlaps(t.c()) || overlaps(t.routes()) {
        return Err(PacketError::RoutedReuse);
    }
    Ok(())
}

// Single assignment per byte: a plain write may not cover bytes that an
// earlier operation of the same graph read or wrote. The only exception is
// an ordered reuse inside a span the caller declared for it: each earlier
// view of those bytes lies entirely inside this write and belongs to an
// ancestor, so all of its reads and writes complete first. The operation
// must not also read the bytes it rewrites.
fn check_reuse(
    v: &Access,
    own: &[Access],
    ancestor: &dyn Fn(usize) -> bool,
    live: &Live<'_>,
    reuse: &[Span],
) -> Result<()> {
    let mut earlier = live.overlapping(v.span).peekable();
    if earlier.peek().is_none() {
        return Ok(());
    }
    if !reuse.iter().any(|r| r.contains(v.span))
        || own.iter().any(|r| !r.write && r.span.overlaps(v.span))
        || earlier.any(|(id, old)| !ancestor(id) || !v.span.contains(old.span))
    {
        return Err(PacketError::Address);
    }
    Ok(())
}

// A read of bytes that this graph wrote. No operation stores an element of
// its output twice, so `dense` on a writer means that it stores every byte
// of its span. All elements of a view lie inside the span of the view.
fn check_read(v: &Access, ancestor: &dyn Fn(usize) -> bool, live: &Live<'_>) -> Result<()> {
    let writers: Vec<(usize, &Access)> = live.writers(v.span).collect();
    if writers.is_empty() {
        return Ok(());
    }
    check_stored(v, ancestor, &writers)
}

// The checks for tests that state each earlier view and its operation.
#[cfg(test)]
fn after<T>(previous: &[(usize, Access)], check: impl FnOnce(&Live<'_>) -> T) -> T {
    let mut live = Live::new(previous.iter().map(|(_, old)| std::slice::from_ref(old)));
    (0..previous.len()).for_each(|i| live.add(i));
    check(&live)
}

#[cfg(test)]
pub(super) fn check_read_of(
    v: &Access,
    ancestors: &[bool],
    previous: &[(usize, Access)],
) -> Result<()> {
    after(previous, |live| {
        check_read(v, &|i| ancestors[previous[i].0], live)
    })
}

#[cfg(test)]
pub(super) fn check_seed_of(v: &Access, previous: &[(usize, Access)]) -> Result<usize> {
    after(previous, |live| check_seed(v, live)).map(|i| previous[i].0)
}

#[cfg(test)]
pub(super) fn check_reuse_of(
    v: &Access,
    own: &[Access],
    ancestors: &[bool],
    previous: &[(usize, Access)],
    reuse: &[Span],
) -> Result<()> {
    after(previous, |live| {
        check_reuse(v, own, &|i| ancestors[previous[i].0], live, reuse)
    })
}

// The views at each index of the outermost axis of `v`, `most` at most. The
// parts must not overlap.
fn outer_parts(v: &Access, most: usize) -> Result<Vec<Access>> {
    let Some((&(count, step), inner)) = v.axes.split_last() else {
        return Err(PacketError::Address);
    };
    if inner.is_empty() || count as usize > most {
        return Err(PacketError::Address);
    }
    // One past the last element of a part, from its first.
    let end = inner
        .iter()
        .map(|&(n, step)| u64::from(n - 1) * u64::from(step))
        .sum::<u64>()
        + 1;
    if u64::from(step) < end {
        return Err(PacketError::Address);
    }
    let elements = inner.iter().map(|a| u64::from(a.0)).product::<u64>();
    (0..u64::from(count))
        .map(|i| {
            let first = i * u64::from(step) * v.kind.bytes();
            Ok(Access {
                span: v
                    .span
                    .subspan(first, end * v.kind.bytes())
                    .map_err(|_| PacketError::Address)?,
                dense: elements == end,
                axes: inner.to_vec(),
                ..*v
            })
        })
        .collect()
}

// Whether ancestors among the operations of `all` stored every element of
// `v` in its format. No writer at all is an error here.
fn check_stored(
    v: &Access,
    ancestor: &dyn Fn(usize) -> bool,
    all: &[(usize, &Access)],
) -> Result<()> {
    let mut writers: Vec<(usize, &Access)> = all
        .iter()
        .filter(|(_, old)| v.span.overlaps(old.span))
        .copied()
        .collect();
    let raw_bytes = v.raw_bytes || writers.iter().any(|(_, old)| old.raw_bytes);
    if raw_bytes {
        // Byte-preserving RDMA exchange read/write: every contributing writer
        // must be a dense strict ancestor covering the entire requested byte span.
        let start = v.span.address();
        for &(id, old) in &writers {
            if !ancestor(id) || !old.dense {
                return Err(PacketError::Address);
            }
        }
        writers.sort_unstable_by_key(|(_, old)| old.span.address());
        let mut covered = start;
        for (_, old) in &writers {
            if old.span.address() <= covered {
                covered = covered.max(old.span.address() + old.span.bytes());
            }
        }
        if covered >= start + v.span.bytes() {
            return Ok(());
        }
        return Err(PacketError::Address);
    }
    if writers.len() == 1 && writers[0].1.span == v.span {
        let (id, old) = writers[0];
        if !ancestor(id) || old.kind != v.kind || (!old.dense && old.axes != v.axes) {
            return Err(PacketError::Address);
        }
        return Ok(());
    }
    // Every contributing writer is ordered before the reader and uses the
    // same element format on aligned boundaries.
    let elem = v.kind.bytes();
    let start = v.span.address();
    if !start.is_multiple_of(elem) || !v.span.bytes().is_multiple_of(elem) {
        return Err(PacketError::Address);
    }
    for &(id, old) in &writers {
        if !ancestor(id)
            || old.kind != v.kind
            || !old.span.address().is_multiple_of(elem)
            || !old.span.bytes().is_multiple_of(elem)
        {
            return Err(PacketError::Address);
        }
    }
    // Subviews (fan-out) and adjacent disjoint partitions (fan-in): dense
    // writers without holes store every byte from the first to the last of
    // the view, so the view itself may skip elements anywhere in its span.
    writers.sort_unstable_by_key(|(_, old)| old.span.address());
    let mut covered = start;
    for (_, old) in writers.iter().filter(|(_, old)| old.dense) {
        if old.span.address() <= covered {
            covered = covered.max(old.span.address() + old.span.bytes());
        }
    }
    if covered >= start + v.span.bytes() && writers.iter().all(|(_, old)| old.dense) {
        return Ok(());
    }
    // A writer with gaps serves only a view of exactly its own elements. A
    // view of several blocks, from one operation or from many, is checked
    // at each index of its outermost axis. The parts are disjoint and so are
    // live writers, so the pairs that still meet at a depth are at most the
    // writers and the parts together.
    outer_parts(v, writers.len())?
        .iter()
        .try_for_each(|part| check_stored(part, ancestor, &writers))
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

#[allow(clippy::too_many_arguments)]
pub(super) fn order(
    graph: &GraphNodes<'_>,
    buffers: &[Span],
    commands: Span,
    kernels: &[KernelBinding],
    verified_h6_table: Option<Span>,
    compact_table: Option<Span>,
    large_closure: bool,
    sram_capacity: Option<u64>,
) -> Result<ValidatedGraph> {
    let nodes = graph.nodes;
    // Bound the quadratic ancestor matrix before allocating it. Windowed
    // Compact and tiled compute graphs may use 2 MiB, joined graphs 8 MiB. In either
    // case every CCB must still fit the ring at its actual producer index.
    let limit = if large_closure {
        window_limit(nodes)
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
    check_reuse_spans(graph.reuse, buffers)?;
    let mut parents = Ancestors::new(n);
    for (i, node) in nodes.iter().enumerate() {
        // Each edge costs at least one MSG_LONG and one FENCE on each
        // of two CPs. Reject impossible fan-in before traversing the graph.
        if node.after.len() > MAX_EDGES {
            return Err(PacketError::Length);
        }
        for &p in &node.after {
            if p >= n || parents.mark(i, p) {
                return Err(PacketError::Job);
            }
        }
    }
    let order = lowest_first(n, |i| &nodes[i].after);
    let mut graph_needs_h6 = false;
    let mut has_compact = false;
    let has_exchange = nodes
        .iter()
        .any(|node| matches!(node.op, Operation::ExternalSignal(_) | Operation::ExternalWait(_)));
    // Views of a node that fails are reported when its turn comes.
    let accesses: Vec<_> = nodes
        .iter()
        .map(|node| graph.parallel.accesses(&node.op, buffers))
        .collect();
    let validated_exchanges = if has_exchange {
        if order.len() < n {
            return Err(PacketError::Job);
        }
        for &i in &order {
            for &p in &nodes[i].after {
                parents.include(i, p);
            }
        }
        let mut resolved_accesses: Vec<Vec<Access>> = vec![Vec::new(); n];
        for &i in &order {
            resolved_accesses[i] = accesses[i].as_ref().map_err(|e| *e)?.clone();
        }
        exchange::validate_dag_exchanges(nodes, &resolved_accesses, &|a, b| parents.has(a, b))
            .map_err(PacketError::Exchange)?
    } else {
        exchange::ValidatedExchanges {
            sig_lanes: Vec::new(),
            two_in_flight: false,
        }
    };
    let mut live = Live::new(accesses.iter().map(|v| v.as_deref().unwrap_or_default()));
    let mut route_writers: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &i in &order {
        let node = &nodes[i];
        if !has_exchange {
            for &p in &node.after {
                parents.include(i, p);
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
            | Operation::Edma(_)
            | Operation::ExternalSignal(_)
            | Operation::ExternalWait(_) => {}
        }
        let views = accesses[i].as_ref().map_err(|e| *e)?;
        check_reuse_op(&node.op, graph.reuse)?;
        let update = updates_output(&node.op);
        let ancestor = |node| parents.has(i, node);
        for v in views {
            if v.write && update {
                // The only second write of a byte: a single update ordered
                // after the store that initialized it in this graph.
                if !ancestor(check_seed(v, &live)?) {
                    return Err(PacketError::Address);
                }
            } else if v.write {
                // Single assignment per byte, or an ordered reuse of it.
                check_reuse(v, views, &ancestor, &live, graph.reuse)?;
            } else {
                check_read(v, &ancestor, &live)?;
            }
        }
        if let Operation::CompactMme(t) = &node.op {
            for (writer_id, _) in live.writers(t.routes()) {
                if !matches!(nodes[writer_id].op, Operation::Tpc(_)) {
                    return Err(PacketError::Sync);
                }
                if !route_writers[i].contains(&writer_id) {
                    route_writers[i].push(writer_id);
                }
            }
        }
        if !update {
            live.retire(i);
        }
        live.add(i);
    }
    if order.len() < n {
        return Err(PacketError::Job);
    }

    let sram_cap = sram_capacity.unwrap_or_else(|| sram_footprint::infer_capacity(buffers));
    let sram_spans = accesses
        .iter()
        .flat_map(|res| res.as_deref().unwrap_or_default().iter().map(|a| a.span));
    let sram_footprint = SramFootprint::from_spans(sram_cap, sram_spans)?;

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
                || !parents.has(m, t)
                || pair_for_tpc[t].is_some()
            {
                continue;
            }
            if !uncovered.iter().all(|&w| w == t || parents.has(t, w)) {
                continue;
            }
            // The last node of any such path is a direct predecessor of `m`.
            let has_between = nodes[m].after.iter().any(|&x| parents.has(x, t));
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
        for (a, by) in covered_by.iter_mut().enumerate() {
            if (a == t || parents.has(t, a)) && by.is_none() {
                *by = Some(m);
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
    let schedule: Vec<ScheduleStep> = lowest_first(u, |idx| &unit_deps[idx])
        .into_iter()
        .map(|idx| units[idx])
        .collect();
    if schedule.len() < u {
        return Err(PacketError::Job);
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
        let (mut trains, mut fused_trains) = (0u32, 0u32);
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
                    trains += 1;
                    fused_trains += u32::from(fused);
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
                Operation::Tpc(_)
                | Operation::Edma(_)
                | Operation::ExternalSignal(_)
                | Operation::ExternalWait(_) => {}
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
        if graph.reuse.iter().any(|r| r.overlaps(route_span)) {
            return Err(PacketError::RoutedReuse);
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
            if live.writers(p_span).next().is_some() {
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

        let resets_wd_seq = mme_wd_dispatches == 1 && !has_exchange;
        let mut flags = CTRL_FLAG_COMPACT_BUCKETS;
        if resets_wd_seq {
            flags |= CTRL_FLAG_RESET_ON_DISPATCH_ECB;
        }
        if fused_trains != 0 {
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
            trains,
            fused_trains,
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
        exchange_sigs: validated_exchanges.sig_lanes,
        two_in_flight: validated_exchanges.two_in_flight,
        sram_footprint,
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
            raw_bytes: false,
        }
    }

    #[test]
    fn check_read_rejects_partial_element_alignment_and_length() {
        let writer = vec![(0, dense_access(0, 64, true, Element::F32))];
        let ancestors = [true, false];
        // Aligned 4-byte subview passes.
        assert!(
            check_read_of(
                &dense_access(4, 16, false, Element::F32),
                &ancestors,
                &writer
            )
            .is_ok()
        );
        // Half-element offset (+2 bytes into F32) fails.
        assert!(
            check_read_of(
                &dense_access(2, 16, false, Element::F32),
                &ancestors,
                &writer
            )
            .is_err()
        );
        // Non-multiple length (6 bytes for F32) fails.
        assert!(
            check_read_of(
                &dense_access(4, 6, false, Element::F32),
                &ancestors,
                &writer
            )
            .is_err()
        );
        // Odd-byte BF16 offset fails.
        let bf_writer = vec![(0, dense_access(0, 64, true, Element::Bf16))];
        assert!(
            check_read_of(
                &dense_access(1, 16, false, Element::Bf16),
                &ancestors,
                &bf_writer
            )
            .is_err()
        );
    }
    /// `rows` rows of `width` elements, `pitch` elements apart.
    fn rows_access(off: u64, [width, rows, pitch]: [u32; 3], write: bool, kind: Element) -> Access {
        let elements = u64::from(rows - 1) * u64::from(pitch) + u64::from(width);
        Access {
            dense: rows == 1 || width == pitch,
            axes: axes([(width, 1), (rows, pitch)]),
            ..dense_access(off, elements * kind.bytes(), write, kind)
        }
    }

    #[test]
    fn a_strided_read_needs_dense_ancestors_under_its_whole_span() {
        let kind = Element::Bf16;
        let write = |off, bytes| dense_access(off, bytes, true, kind);
        // Two columns of every 8-element row, four rows: bytes 4..56.
        let view = rows_access(4, [2, 4, 8], false, kind);
        assert_eq!(view.span.bytes(), 52);
        let check = |view: &Access, writers: &[(usize, Access)], ancestors: &[bool]| {
            check_read_of(view, ancestors, writers).is_ok()
        };
        let accept = |writers: &[(usize, Access)]| check(&view, writers, &[true; 4]);
        // Inside one writer, at either end of it and exactly over it.
        assert!(accept(&[(0, write(0, 64))]));
        assert!(accept(&[(0, write(4, 60))]));
        assert!(accept(&[(0, write(0, 56))]));
        assert!(accept(&[(0, write(4, 52))]));
        // Across two adjacent writers that meet between rows, inside a row
        // of the view and in one of its gaps, in either order.
        for cut in [16, 22, 28, 34, 38] {
            assert!(accept(&[(0, write(0, cut)), (1, write(cut, 64 - cut))]));
            assert!(accept(&[(0, write(cut, 64 - cut)), (1, write(0, cut))]));
        }
        assert!(accept(&[
            (0, write(0, 16)),
            (1, write(32, 32)),
            (2, write(16, 16)),
        ]));
        // Past the last or before the first written byte, one element off.
        assert!(!accept(&[(0, write(0, 54))]));
        assert!(!accept(&[(0, write(6, 58))]));
        assert!(!accept(&[(0, write(0, 32)), (1, write(32, 22))]));
        // A gap between the writers, even where the view skips elements.
        assert!(!accept(&[(0, write(0, 20)), (1, write(22, 42))]));
        assert!(!accept(&[(0, write(0, 10)), (1, write(12, 52))]));
        // One of the writers is no ancestor, alone or as a partner, even
        // if only skipped elements lie in it.
        let two = [(0, write(0, 32)), (1, write(32, 32))];
        assert!(!check(&view, &[(0, write(0, 64))], &[false]));
        assert!(!check(&view, &[(0, write(4, 52))], &[false]));
        assert!(!check(&view, &two, &[true, false]));
        assert!(!check(&view, &two, &[false, true]));
        let three = [(0, write(0, 10)), (1, write(10, 6)), (2, write(16, 48))];
        assert!(check(&view, &three, &[true; 3]));
        assert!(!check(&view, &three, &[true, false, true]));
        // Another element type, over the span exactly or around it.
        for (off, bytes) in [(0, 64), (4, 52)] {
            let other = dense_access(off, bytes, true, Element::F32);
            assert!(!accept(&[(0, other)]));
        }
        assert!(!accept(&[
            (0, write(0, 32)),
            (1, dense_access(32, 32, true, Element::Fp8_143)),
        ]));
        // Half an element off, and writers that end inside an element.
        let odd = rows_access(5, [2, 4, 8], false, kind);
        assert!(!check(&odd, &[(0, write(0, 64))], &[true]));
        assert!(!accept(&[(0, write(0, 33)), (1, write(33, 31))]));
        // A writer with gaps serves only the view of exactly its rows.
        let pitched = |off, shape| [(0, rows_access(off, shape, true, kind))];
        assert!(accept(&pitched(4, [2, 4, 8])));
        assert!(!accept(&pitched(0, [4, 4, 8])));
        assert!(!accept(&pitched(4, [6, 3, 10])));
        assert!(!accept(&[
            (0, write(0, 32)),
            (1, rows_access(32, [4, 2, 8], true, kind)),
        ]));
    }

    // Dense writers with holes between them serve a view whose parts avoid
    // the holes. Parts that overlap would let the work grow with each axis.
    #[test]
    fn views_split_into_disjoint_parts_only() {
        let kind = Element::Bf16;
        let write = |at: u64| dense_access(at * 2, 8, true, kind);
        // Elements 0 to 3 and 16 to 19.
        let writers = [(0, write(0)), (1, write(16))];
        let view = |dims: &[(u32, u32)]| Access {
            axes: axes(dims.iter().copied()),
            ..rows_access(0, [4, 2, 16], false, kind)
        };
        let accept = |v: &Access| check_read_of(v, &[true; 2], &writers).is_ok();
        assert!(accept(&view(&[(4, 1), (2, 16)])));
        assert!(!accept(&view(&[(2, 1), (2, 16), (2, 2)])));
        // A third part would lie in the hole.
        assert!(!accept(&view(&[(4, 1), (3, 8)])));
        assert!(
            check_read_of(&view(&[(4, 1), (2, 16)]), &[true, false], &writers).is_err(),
            "one writer is no ancestor"
        );
    }

    // Every small view against every pair of writers. A model marks each
    // byte that an ancestor of the same type stored. An accepted view finds
    // all of its elements marked, and a view over dense ancestors is
    // refused only if its span holds an unmarked byte.
    #[test]
    fn accepted_views_read_only_bytes_of_ancestors() {
        const N: u32 = 12;
        let kind = Element::Bf16;
        let mut shapes = Vec::new();
        for width in 1..=N {
            for (rows, pitch) in (1..=3).flat_map(|r| (width..=N).map(move |p| (r, p))) {
                let extent = (rows - 1) * pitch + width;
                if rows == 1 && pitch != width {
                    continue;
                }
                shapes.extend(
                    (0..(N + 1).saturating_sub(extent)).map(|at| (at, [width, rows, pitch])),
                );
            }
        }
        let elements = |(at, [width, rows, pitch]): (u32, [u32; 3])| {
            (0..rows).flat_map(move |r| (0..width).map(move |c| at + r * pitch + c))
        };
        let access = |(at, shape), write| rows_access(u64::from(at) * 2, shape, write, kind);
        let (mut accepted, mut strided) = (0, 0);
        for (i, &x) in shapes.iter().enumerate() {
            for &y in &shapes[i..] {
                let writers = [(0, access(x, true)), (1, access(y, true))];
                // The graph keeps the spans of live writers apart.
                if writers[0].1.span.overlaps(writers[1].1.span) {
                    continue;
                }
                let dense = writers.iter().all(|(_, w)| w.dense);
                for ancestors in [[true, true], [true, false]] {
                    let mut stored = [false; N as usize];
                    for (at, ok) in [(x, ancestors[0]), (y, ancestors[1])] {
                        elements(at).for_each(|e| stored[e as usize] |= ok);
                    }
                    for &v in &shapes {
                        let view = access(v, false);
                        let touched = writers.iter().any(|(_, w)| w.span.overlaps(view.span));
                        let ok = check_read_of(&view, &ancestors, &writers).is_ok();
                        let last = elements(v).last().unwrap();
                        let full = (v.0..=last).all(|e| stored[e as usize]);
                        if ok && touched {
                            assert!(elements(v).all(|e| stored[e as usize]), "{x:?} {y:?} {v:?}");
                            accepted += 1;
                            strided += u32::from(!view.dense);
                        } else if touched && dense {
                            assert!(!full, "{x:?} {y:?} {v:?} refused");
                        }
                    }
                }
            }
        }
        assert!(accepted > 1000 && strided > 1000, "{accepted} {strided}");
    }
}
