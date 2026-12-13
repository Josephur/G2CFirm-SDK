// SPDX-License-Identifier: MIT OR Apache-2.0
//! Move complete matrix nodes, never pieces of an operation or TPC work.
use super::*;

pub(super) fn schedule(
    g: &chains::Grouped<'_>,
    steps: &mut [ScheduleStep],
    commands: Span,
    partition: &Partition,
    report: &mut ScheduleReport,
) -> Result<()> {
    let n = g.nodes.len();
    let mut region = vec![0; n];
    let mut next = vec![None; n];
    let mut boundaries = 0;
    for &step in steps.iter() {
        match step {
            Single(i) if !matches!(g.nodes[i].op, Operation::CompactMme(_)) => {
                region[i] = boundaries
            }
            _ => boundaries += 1,
        }
    }
    // This lookup is used only for a node with exactly one real consumer.
    for (id, node) in g.nodes.iter().enumerate() {
        for &input in &node.after {
            next[input] = Some(id);
        }
    }
    // In a Compact graph the final stock sink has a synthetic consumer.
    // Keep that sink last, even if it belongs to a chain.
    let last = if boundaries > 0 {
        steps.last().copied()
    } else {
        None
    };
    let last_tpc = ids(steps)
        .filter(|&id| matches!(g.nodes[id].op, Operation::Tpc(_)))
        .last();
    let mut claimed = vec![false; n];
    let mut triples = vec![None; n];
    // Earlier adjacent matches take precedence on overlapping chains.
    for adjacent in [true, false] {
        for (pos, &step) in steps.iter().enumerate() {
            let mid = match step {
                FusedTpcCompact { tpc, .. } if !adjacent => {
                    report.blocked_chains.push((tpc, ChainBlock::Publication));
                    continue;
                }
                Single(i) if matches!(g.nodes[i].op, Operation::Tpc(_)) && !claimed[i] => i,
                _ => continue,
            };
            let candidate = || {
                let [a] = *g.nodes[mid].after.as_slice() else {
                    return Err(ChainBlock::Inputs(g.nodes[mid].after.len()));
                };
                let Some(b) = next[mid].filter(|_| g.consumers[mid] == 1) else {
                    return Err(ChainBlock::Consumers {
                        node: mid,
                        count: if next[mid].is_some() {
                            g.consumers[mid]
                        } else {
                            0
                        },
                    });
                };
                g.check_chain(a, mid, b, commands)?;
                if region[a] != region[mid]
                    || region[b] != region[mid]
                    || (last == Some(Single(b)) && last_tpc != Some(mid))
                {
                    return Err(ChainBlock::Boundary);
                }
                for id in [a, b] {
                    if claimed[id] {
                        return Err(ChainBlock::Overlap(id));
                    }
                }
                Ok((a, b))
            };
            match candidate() {
                Ok((a, b))
                    if !adjacent
                        || (pos > 0
                            && steps[pos - 1] == Single(a)
                            && steps.get(pos + 1) == Some(&Single(b))) =>
                {
                    for id in [a, mid, b] {
                        claimed[id] = true;
                    }
                    triples[mid] = Some((a, b));
                }
                Err(reason) if !adjacent => report.blocked_chains.push((mid, reason)),
                _ => (),
            }
        }
    }
    // Delay a producer to its only consumer, and advance that consumer's
    // only successor (which depends on it alone). No other edge crosses
    // either move in the wrong direction. A chain ending at the final sink
    // may instead be moved as a whole to the end after the last other TPC.
    let mut output = Vec::with_capacity(steps.len());
    let mut suffix = None;
    for &step in steps.iter() {
        let mid = match step {
            Single(id) if claimed[id] => id,
            _ => {
                output.push(step);
                continue;
            }
        };
        if let Some((a, b)) = triples[mid] {
            let chain = [Single(a), step, Single(b)];
            if Some(Single(b)) == last {
                suffix = Some(chain);
            } else {
                output.extend(chain);
            }
        }
    }
    if let Some(chain) = suffix {
        output.extend(chain);
    }
    if output.len() != steps.len() || last.is_some() && last != output.last().copied() {
        return Err(PacketError::Job);
    }
    // Protect forks and joins before searching for independent pairs.
    // A caller may list a control-only sibling first. A complete reader
    // can advance across siblings with that same, sole predecessor.
    // Both the control and data edges still originate at the TPC.
    reserve_branches(g, &mut output, &mut claimed, last, commands);
    // Keep selected triples, protected tails and route fences atomic.
    for free in output.split_mut(|&step| match step {
        Single(id) => {
            claimed[id] || Some(step) == last || matches!(g.nodes[id].op, Operation::CompactMme(_))
        }
        _ => true,
    }) {
        arrange(g, free, partition, commands);
    }
    steps.copy_from_slice(&output);
    Ok(())
}

fn reserve_branches(
    g: &chains::Grouped<'_>,
    steps: &mut [ScheduleStep],
    claimed: &mut [bool],
    last: Option<ScheduleStep>,
    commands: Span,
) {
    for i in 1..steps.len() {
        let (Single(a), Single(t)) = (steps[i - 1], steps[i]) else {
            continue;
        };
        if claimed[a] || claimed[t] || !is_tpc(g, steps[i]) || !g.nodes[t].after.contains(&a) {
            continue;
        }
        let start = i + 1;
        for j in start..steps.len() {
            let Single(b) = steps[j] else { break };
            let node = &g.nodes[b];
            if claimed[b]
                || node.after != [t]
                || !matches!(node.op, Operation::Gemm(_))
                || (j != start && Some(steps[j]) == last)
            {
                break;
            }
            if g.branch_candidate(a, t, b, commands).is_some() {
                steps[start..=j].rotate_right(1);
                for id in [a, t, b] {
                    claimed[id] = true;
                }
                break;
            }
        }
    }
}

fn is_tpc(g: &chains::Grouped<'_>, step: ScheduleStep) -> bool {
    matches!(step, Single(i) if matches!(g.nodes[i].op, Operation::Tpc(_)))
}

// All members of 'later' follow all members of 'earlier' in a contiguous
// topological slice. Swapping the two blocks needs only a direct edge test.
fn crosses(g: &chains::Grouped<'_>, earlier: &[ScheduleStep], later: &[ScheduleStep]) -> bool {
    ids(later).any(|i| {
        g.nodes[i]
            .after
            .iter()
            .any(|&d| earlier.contains(&Single(d)))
    })
}

// Gather adjacent TPC lists up to the checked context and gate limits.
// Slide intervening matrices left as a block, or the next TPC left if
// that is the legal direction. Do not give up an already packed list.
fn gather(g: &chains::Grouped<'_>, s: &mut [ScheduleStep], mut start: usize) -> usize {
    let mut len = 1;
    while len < tpc_train::SLOTS {
        let end = start + len;
        let Some(gap) = s[end..].iter().position(|&step| is_tpc(g, step)) else {
            break;
        };
        let next = end + gap;
        let mut proposed = s[start..end].to_vec();
        proposed.push(s[next]);
        if g.tpc_run(&proposed).is_none_or(|t| t.work.len() != len + 1) {
            break;
        }
        if gap != 0 {
            if !crosses(g, &s[start..end], &s[end..next]) {
                s[start..next].rotate_left(len);
                start += gap;
            } else if !crosses(g, &s[end..next], &s[next..=next]) {
                s[end..=next].rotate_right(1);
            } else {
                break;
            }
        }
        len += 1;
    }
    start
}

fn arrange(g: &chains::Grouped<'_>, s: &mut [ScheduleStep], partition: &Partition, commands: Span) {
    let mut free = 0;
    while let Some(skip) = s[free..].iter().position(|&step| is_tpc(g, step)) {
        if g.wide() {
            // Pulling a later TPC across a fork can make its entire list
            // depend on the matrix work beside this TPC. Preserve a ready
            // multi-WD pair before trying the ordinary gather heuristic.
            let pos = free + skip;
            let mut end = None;
            for i in free.max(pos.saturating_sub(Train::STOCK_LIMIT))..=pos {
                let Some(pair) = g.independent(&s[i..], commands, partition) else {
                    continue;
                };
                if matches!(
                    pair.kind(g),
                    WorkKind::IndependentRun { .. } | WorkKind::IndependentReduction { .. }
                ) {
                    end = Some(i + pair.len());
                    break;
                }
            }
            if let Some(next) = end {
                free = next;
                continue;
            }
        }
        let start = gather(g, s, free + skip);
        let Some(run) = g.tpc_list(&s[start..]) else {
            break;
        };
        let end = start + run.work.len();
        // Search only neighboring stock runs. Do not move a matrix past a
        // reader, including control edges, or steal a previously used mate.
        let mut left = None;
        for i in (free..start).rev() {
            let Single(id) = s[i] else {
                break;
            };
            if g.check_pair(id, &run, &s[start..end], partition).is_ok()
                && !crosses(g, &s[i..=i], &s[i + 1..start])
            {
                left = Some(i);
                break;
            }
        }
        free = end;
        if let Some(i) = left {
            s[i..start].rotate_left(1);
            continue;
        }
        for i in end..s.len() {
            let Single(id) = s[i] else {
                break;
            };
            if is_tpc(g, s[i]) {
                break;
            }
            if g.check_pair(id, &run, &s[start..end], partition).is_ok()
                && !crosses(g, &s[end..i], &s[i..=i])
            {
                s[end..=i].rotate_right(1);
                free += 1;
                break;
            }
        }
    }
}
