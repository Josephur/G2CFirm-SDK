// SPDX-License-Identifier: MIT OR Apache-2.0
//! Correlate queue envelopes with the final checked dispatch sequence.
//! Keep this separate from the logical plan. Two equivalent schedules
//! can have different static signals, relay counts and window boundaries.
use super::*;

/// One scheduler dispatch in a graph, including unmarked lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchInfo {
    /// The work group index and first zero-based tile. For planned graphs the
    /// index also points into [ScheduleReport::groups].
    /// An ordinary product may span several dispatches. A train, pair
    /// or fused group always has a single entry with `tile == 0`. The last
    /// list of an FP32 product above 64 tiles can also hold later nodes.
    /// It starts at a nonzero tile of the first node in the group.
    Work { group: usize, tile: u32 },
    /// Static completion notification from the specified producer group.
    Signal(Group),
    /// Static MME list releasing TPC workers. Embedded releases within
    /// work lists remain part of that work dispatch.
    TpcRelay,
    /// Static TPC notification paired with the MME relay in one dispatch.
    SignalAndRelay,
}

impl Dag {
    /// One entry per compute credit, indexed by the zero-based dispatch
    /// within this DAG. Includes unmarked lists, excludes cursor resets.
    /// Available on original graphs, including fixed-order schedules.
    pub fn dispatch_map(&self) -> Option<&[DispatchInfo]> {
        (!self.dispatch_map.is_empty()).then_some(&self.dispatch_map)
    }

    /// Original node indices in a work dispatch. Static lists and indices
    /// outside this graph have no nodes. Multiple tiles share the same slice.
    /// Nodes behind the last tiles of a wide product appear only there.
    pub fn dispatch_nodes(&self, dispatch: usize) -> Option<&[usize]> {
        let DispatchInfo::Work { group, .. } = *self.dispatch_map.get(dispatch)? else {
            return None;
        };
        if let Some(report) = &self.report {
            Some(&report.groups.get(group)?.nodes)
        } else {
            let ids = self.linear.group(group)?;
            let last = || {
                let mut later = self.dispatch_map[dispatch + 1..].iter();
                !later.any(|e| matches!(e, DispatchInfo::Work { group: g, .. } if *g == group))
            };
            Some(if ids.len() == 1 || last() {
                ids
            } else {
                &ids[..1]
            })
        }
    }

    pub(super) fn index_linear(&mut self, nodes: &[Node]) -> Result<()> {
        if self.linear.ids.len() != nodes.len() {
            return Err(PacketError::Job);
        }
        let work = (0..self.linear.ends.len()).map(|index| {
            let packed = self.linear.packed_products.binary_search(&index).is_ok();
            let ids = self.linear.group(index).expect("recorded group");
            let kind = (packed && ids.len() == 1).then_some(WorkKind::MatrixRun);
            (ids, kind, if packed { pipeline::LONG_LIMIT } else { 1 })
        });
        self.dispatch_map = index(nodes, &self.dispatches, work)?;
        self.widest = self.widest_product(nodes);
        Ok(())
    }

    // The product with the most work dispatches, if it takes several.
    pub(super) fn widest_product(&self, nodes: &[Node]) -> Option<WideProduct> {
        let mut widest: Option<WideProduct> = None;
        let mut current = (usize::MAX, 0);
        for (i, entry) in self.dispatch_map.iter().enumerate() {
            let DispatchInfo::Work { group, .. } = *entry else {
                continue;
            };
            current = if current.0 == group {
                (group, current.1 + 1)
            } else {
                (group, 1)
            };
            if current.1 > widest.map_or(1, |w| w.completions) {
                let [node, ..] = *self.dispatch_nodes(i)? else {
                    continue;
                };
                widest = Some(WideProduct {
                    node,
                    tiles: validate::stock_counts(&nodes[node].op).1,
                    completions: current.1,
                });
            }
        }
        widest
    }
}

/// A product whose tiles take more than one work dispatch.
#[derive(Clone, Copy)]
pub(super) struct WideProduct {
    pub(super) node: usize,
    pub(super) tiles: u32,
    pub(super) completions: u32,
}

impl WideProduct {
    pub(super) fn exceeds(self, total: u32, depth: u32) -> PacketError {
        PacketError::Tiles {
            node: self.node,
            tiles: self.tiles,
            completions: self.completions,
            total,
            limit: depth.saturating_sub(1),
        }
    }
}

// Fixed-order policies need only the group boundaries and original IDs.
// Do not run a second planner to guess how the first partitioned the work.
#[derive(Default)]
pub(super) struct LinearGroups {
    ids: Vec<usize>,
    ends: Vec<usize>,
    packed_products: Vec<usize>,
}

impl LinearGroups {
    pub(super) fn push(&mut self, ids: impl Iterator<Item = usize>) {
        self.ids.extend(ids);
        self.ends.push(self.ids.len());
    }

    // A singleton normally emits a work dispatch per tile. A product
    // packed by the mixed encoder occupies consecutive whole lists.
    pub(super) fn mark_packed_product(&mut self) {
        self.packed_products.push(self.ends.len());
    }

    fn group(&self, index: usize) -> Option<&[usize]> {
        let start = if index == 0 {
            0
        } else {
            *self.ends.get(index - 1)?
        };
        self.ids.get(start..*self.ends.get(index)?)
    }
}

impl ScheduleReport {
    // Walk the final dispatches after all window boundaries are fixed.
    // A paired barrier is a single dispatch even if both groups have WDs.
    pub(super) fn index_dispatches(
        &self,
        nodes: &[Node],
        dispatches: &[Dispatch],
    ) -> Result<Box<[DispatchInfo]>> {
        index(
            nodes,
            dispatches,
            self.groups
                .iter()
                .map(|g| (g.nodes.as_slice(), Some(g.kind), 1)),
        )
    }
}

fn index<'a>(
    nodes: &[Node],
    dispatches: &[Dispatch],
    groups: impl Iterator<Item = (&'a [usize], Option<WorkKind>, usize)>,
) -> Result<Box<[DispatchInfo]>> {
    let mut work = groups.enumerate().flat_map(|(index, (ids, kind, step))| {
        // A packed product records the first physical tile in each list.
        let count = match (ids, kind) {
            ([id, ..], _) if step > 1 => validate::stock_counts(&nodes[*id].op).1,
            ([id], None | Some(WorkKind::Matrix)) => {
                validate::stock_counts(&nodes[*id].op).1.max(1)
            }
            _ => 1,
        };
        (0..count).step_by(step).map(move |tile| {
            // Later nodes join only the last list of a wide product.
            let last = tile as usize + step >= count as usize;
            (index, tile, if last { ids } else { &ids[..1] }, kind)
        })
    });
    let mut map = Vec::with_capacity(dispatches.len());
    for dispatch in dispatches {
        let entry = match dispatch {
            Dispatch::Single(job, ..) if job.context.is_none() && job.group != Group::Edma => {
                match (job.group, job.per_engine) {
                    (Group::Mme, true) => DispatchInfo::TpcRelay,
                    (group, false) => DispatchInfo::Signal(group),
                    _ => return Err(PacketError::Job),
                }
            }
            Dispatch::Fused([(a, ..), (b, ..)])
                if a.context.is_none()
                    && b.context.is_none()
                    && a.group == Group::Tpc
                    && b.group == Group::Mme
                    && !a.per_engine
                    && b.per_engine =>
            {
                DispatchInfo::SignalAndRelay
            }
            Dispatch::Independent([(t, ..),(w,1,1)]) if w.context.is_none() && w.group == Group::Mme => {
                let (group,tile,ids,_) = work.next().ok_or(PacketError::Job)?;
                let [copy,wait] = *ids else { return Err(PacketError::Job); };
                if !matches!(nodes[copy].op,Operation::Tpc(_))
                    || !matches!(nodes[wait].op,Operation::ExternalWait(_))
                    || t.group!=Group::Tpc || t.context.is_none() || !w.per_engine
                {
                    return Err(PacketError::Job);
                }
                DispatchInfo::Work {group,tile}
            }
            Dispatch::ExternalSignal(job) | Dispatch::ExternalWait(job) => {
                let (group, tile, ids, _) = work.next().ok_or(PacketError::Job)?;
                let [id, ..] = *ids else {
                    return Err(PacketError::Job);
                };
                let ok_op = matches!(
                    (dispatch, &nodes[id].op),
                    (Dispatch::ExternalSignal(_), Operation::ExternalSignal(_))
                        | (Dispatch::ExternalWait(_), Operation::ExternalWait(_))
                );
                if !ok_op || job.group != Group::Mme || job.context.is_some() || !job.per_engine {
                    return Err(PacketError::Job);
                }
                DispatchInfo::Work { group, tile }
            }
            _ => {
                let (group, tile, ids, kind) = work.next().ok_or(PacketError::Job)?;
                let mut engines = [false; 3];
                for &i in ids {
                    let group = match nodes[i].op {
                        Operation::Tpc(_) => Group::Tpc,
                        ref op if op.uses_compute_edma() => Group::Edma,
                        _ => Group::Mme,
                    };
                    engines[group as usize] = true;
                }
                let mut actual = [false; 3];
                let mut add = |job: &Job| {
                    if job.context.is_none() != (job.group == Group::Edma)
                        || std::mem::replace(&mut actual[job.group as usize], true)
                    {
                        return Err(PacketError::Job);
                    }
                    Ok(())
                };
                match dispatch {
                    Dispatch::Single(j, ..) => add(j)?,
                    Dispatch::ExternalSignal(_) | Dispatch::ExternalWait(_) => {
                        return Err(PacketError::Job);
                    }
                    Dispatch::Three(triple) => {
                        for (j, ..) in triple {
                            add(j)?;
                        }
                    }
                    Dispatch::Fused(p)
                    | Dispatch::Forward(p)
                    | Dispatch::Prefixed(p)
                    | Dispatch::Independent(p)
                    | Dispatch::Pipeline(p) => {
                        for (j, ..) in p {
                            add(j)?;
                        }
                    }
                }
                if actual != engines || kind.is_some_and(|k| !matches_kind(dispatch, k)) {
                    return Err(PacketError::Job);
                }
                DispatchInfo::Work { group, tile }
            }
        };
        map.push(entry);
    }
    if work.next().is_some() {
        return Err(PacketError::Job);
    }
    Ok(map.into_boxed_slice())
}

fn matches_kind(dispatch: &Dispatch, kind: WorkKind) -> bool {
    use WorkKind::*;
    let pair = |[(a, ..), (b, ..)]: &[(Job, u32, u32); 2], first| {
        a.context.is_some() && b.context.is_some() && a.group == first && a.group != b.group
    };
    match (dispatch, kind) {
        (Dispatch::Single(j, ..), Matrix | MatrixRun) => j.group == Group::Mme,
        (Dispatch::Single(j, ..), Tpc(_)) => j.group == Group::Tpc,
        (Dispatch::Fused(j), Chain) | (Dispatch::Forward(j), MatrixToTpc { .. }) => {
            pair(j, Group::Mme)
        }
        (Dispatch::Fused(j), Publication)
        | (Dispatch::Prefixed(j), PublicationWithProduct { .. }) => pair(j, Group::Tpc),
        (
            Dispatch::Independent(j) | Dispatch::Pipeline(j),
            Independent { .. }
            | IndependentRun { .. }
            | IndependentReduction { .. }
            | IndependentCompact { .. },
        ) => pair(j, Group::Mme),
        _ => false,
    }
}
