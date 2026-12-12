// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

struct Access {
    span: Span,
    write: bool,
    kind: Element,
    dense: bool,
    // Merge contiguous dimensions so dense edges can reshape, while
    // preserving every physical gap of a strided view.
    axes: Vec<(u32, u32)>,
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

fn accesses(op: &Operation, buffers: &[Span]) -> Result<Vec<Access>> {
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
            BLayout::Kn,
        ),
        Operation::Fp32(g) => (
            g.matrix_spans(),
            g.dimensions(),
            g.row_strides(),
            Element::Bf16,
            Element::F32,
            g.b_layout(),
        ),
        Operation::Tpc(t) => {
            return t
                .views
                .iter()
                .map(|v| {
                    if !buffers.iter().any(|b| b.contains(v.tensor.buffer)) {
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
    [(m, k), b, (m, n)]
        .into_iter()
        .enumerate()
        .map(|(i, (rows, cols))| {
            let (base, len) = spans[i];
            let span = buffers
                .iter()
                .find_map(|b| b.subspan(base.checked_sub(b.address())?, len).ok())
                .ok_or(PacketError::Address)?;
            let kind = if i == 2 { output } else { input };
            let elements = u64::from(rows) * u64::from(cols);
            Ok(Access {
                span,
                write: i == 2,
                kind,
                dense: elements.checked_mul(kind.bytes()) == Some(span.bytes()),
                axes: axes([(cols, 1), (rows, pitches[i])]),
            })
        })
        .collect()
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
        if !ancestors[id]
            || old.kind != v.kind
            || (!(old.dense && v.dense) && old.axes != v.axes)
        {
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

pub(super) fn order(
    nodes: &[Node],
    buffers: &[Span],
    commands: Span,
    kernels: &[KernelBinding],
    verified_h6_table: Option<Span>,
) -> Result<(Vec<usize>, bool)> {
    // Even the shortest list consumes at least 56 CCB bytes. Bound graph
    // scratch before allocating the transitive closure.
    let n = nodes.len();
    if n == 0 {
        return Err(PacketError::Empty);
    }
    if n > (RING - 256) / 56 || n as u64 > commands.bytes() / PAGE as u64 {
        return Err(PacketError::Length);
    }
    for &KernelBinding {
        window,
        needs_h6,
        ..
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
    let base = commands.address();
    let mut owned = buffers.to_vec();
    owned.extend(kernels.iter().map(|k| k.window));
    owned.push(commands);
    if let Some(table) = verified_h6_table {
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
        if node.after.len() > CONTEXT / (2 * 24) {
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
    let mut resident = None;
    let mut graph_needs_h6 = false;
    let mut previous: Vec<(usize, Access)> = Vec::new();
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
        if let Operation::Tpc(t) = &node.op {
            if t.needs_h6 && verified_h6_table.is_none() {
                return Err(PacketError::Sync);
            }
            if !kernels.iter().any(|k| {
                k.window == t.code && k.digest == t.digest && k.needs_h6 == t.needs_h6
            }) || (t.cache == Cache::Resident && resident != Some(t.code))
            {
                return Err(PacketError::Job);
            }
            graph_needs_h6 |= t.needs_h6;
            resident = Some(t.code);
        }
        let views = accesses(&node.op, buffers)?;
        for v in &views {
            if v.write {
                // Single assignment per byte. No conflicting writers and no
                // out-of-order or write-after-read hazards against earlier views.
                if previous.iter().any(|(_, old)| v.span.overlaps(old.span)) {
                    return Err(PacketError::Address);
                }
            } else {
                check_read(v, &parents[i], &previous)?;
            }
        }
        previous.extend(views.into_iter().map(|v| (i, v)));
        done[i] = true;
        order.push(i);
    }
    Ok((order, graph_needs_h6))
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
        assert!(check_read(&dense_access(4, 16, false, Element::F32), &ancestors, &writer).is_ok());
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
