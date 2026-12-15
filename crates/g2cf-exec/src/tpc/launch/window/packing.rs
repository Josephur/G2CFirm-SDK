// SPDX-License-Identifier: MIT OR Apache-2.0
//! Use a launch profile to choose placements. Only the encoder can decide
//! whether it is safe to elide a prefetch in a real command list.
use super::*;
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
};

/// Permitted layouts for [KernelWindow::pack]. A mixed group needs a
/// verified H6 table even when a plain member is used in isolation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowPacking {
    /// Keep lookup and plain programs separate. Only group short programs.
    Uniform32,
    /// Combine plain and lookup programs up to 32 KiB. Assumes H6 is
    /// available even on lists which previously needed no table.
    Mixed32,
    /// Like [Self::Mixed32], also consider a full fetch at twice the byte cost.
    Mixed64,
}

type Pair = (usize, usize);

#[derive(Default)]
struct Benefit {
    adjacent: usize,
    saved: usize,
}

// Score *all* possible pair merges in one pass. Only the current run and
// the run immediately before it can save a fetch here. For A,B,A,B, keep
// the maximum prefix seen by the whole pair. At B,C, start with B alone.
fn score(lists: &[&[(usize, u32)]], slot: &[usize]) -> (Vec<usize>, BTreeMap<Pair, Benefit>) {
    let mut loads = vec![0; slot.len()];
    let mut pairs = BTreeMap::new();
    for &list in lists {
        let mut last_program = None;
        let mut last_slot = None;
        let mut pair = None;
        let (mut active, mut joint) = (0, 0);
        for &(program, workers) in list {
            // Growth at the same entry always starts a fresh list.
            // Shrinking at that entry changes its grid, so the encoder
            // reloads the program too, without forgetting other workers.
            let same = last_program.filter(|&(id, _)| id == program);
            if same.is_some_and(|(_, n)| workers > n) {
                last_slot = None;
                pair = None;
                active = 0;
                joint = 0;
            }
            let reload = same.is_some_and(|(_, n)| workers < n);
            last_program = Some((program, workers));
            let current = slot[program];
            if let Some(prior) = last_slot {
                if prior != current {
                    let key = (current.min(prior), current.max(prior));
                    if pair != Some(key) {
                        joint = active;
                        pair = Some(key);
                    }
                    pairs.entry(key).or_insert_with(Benefit::default).adjacent += 1;
                    active = 0;
                }
            }
            if reload || workers > active {
                loads[current] += 1;
                if let Some(key) = pair {
                    if !reload && workers <= joint {
                        pairs.entry(key).or_default().saved += 1;
                    }
                }
                active = active.max(workers);
            }
            joint = joint.max(workers);
            last_slot = Some(current);
        }
    }
    (loads, pairs)
}

#[derive(Clone, Copy)]
struct Group {
    size: usize,
    full: bool,
    lookup: bool,
    fixed: bool,
}

impl Group {
    fn union(self, other: Self, policy: WindowPacking) -> Option<Self> {
        let size = self.size + other.size;
        let full = self.full || other.full || size > KERNEL_BYTES as usize / 2;
        if self.fixed
            || other.fixed
            || size > KERNEL_BYTES as usize
            || full && policy != WindowPacking::Mixed64
            || self.lookup != other.lookup && policy == WindowPacking::Uniform32
        {
            return None;
        }
        Some(Self {
            size,
            full,
            lookup: self.lookup || other.lookup,
            fixed: false,
        })
    }

    fn units(self, calls: usize) -> usize {
        if self.full { calls * 2 } else { calls }
    }
}

fn assign(mut groups: Vec<Group>, lists: &[&[(usize, u32)]], policy: WindowPacking) -> Vec<usize> {
    let mut slot: Vec<_> = (0..groups.len()).collect();
    loop {
        let (loads, pairs) = score(lists, &slot);
        let best = pairs
            .into_iter()
            .filter_map(|((a, b), hit)| {
                let group = groups[a].union(groups[b], policy)?;
                let before = groups[a].units(loads[a]) + groups[b].units(loads[b]);
                let after = group.units(loads[a] + loads[b] - hit.saved);
                if hit.saved == 0 || after >= before {
                    return None;
                }
                Some((
                    (
                        before - after,
                        hit.saved,
                        hit.adjacent,
                        Reverse(group.size),
                        Reverse((a, b)),
                    ),
                    group,
                ))
            })
            .max_by_key(|x| x.0);
        let Some(((_, _, _, _, Reverse((a, b))), combined)) = best else {
            break;
        };
        groups[a] = combined;
        for item in &mut slot {
            if *item == b {
                *item = a;
            }
        }
    }
    slot
}

impl KernelWindow {
    #[cfg(test)]
    pub(in crate::tpc) fn profile_loads(visits: &[(usize, u32)], slots: &[usize]) -> usize {
        score(&[visits], slots).0.iter().sum()
    }

    /// Suggest shared windows for **reviewed, position-independent** programs.
    /// See [Self::new] for the required control flow and relocation checks.
    /// This is opt-in because placement needs that review and the cost model
    /// cannot predict elapsed time. Measure the chosen layout on the target.
    ///
    /// Supply distinct authenticated kernels. Each profile list contains
    /// `(kernel_index, active_workers)` in launch order, starting at rank
    /// zero and using prefetch launches. Split at real list boundaries.
    /// Repeating a list increases its weight. The profile only selects
    /// neighbors. The encoder checks the actual grid and cache state anew.
    ///
    /// Greedily reduce estimated bytes per list, counting once per fetch
    /// command regardless of worker count. Break ties by commands saved.
    /// This assumes consecutive calls of one kernel with the same worker
    /// count use compatible grids and tensor layouts. Actual timing also
    /// depends on worker count, waits and the cost of H6 setup.
    ///
    /// Programs with an absolute jump stay separate. Check each proposed
    /// [offset](Self::offset_of) before use. Execution must stop within
    /// each text, even when another entry immediately follows it.
    /// The result contains only shared groups, each with its input indices
    /// in offset order and an authenticated window. Stage other kernels
    /// individually. Each kernel is assigned at most once.
    ///
    /// ```
    /// use g2cf_exec::{kernel::Kernel, packets::PacketError,
    ///     tpc::{BF16_ADD, U32_ROUTE, KernelWindow, WindowPacking}};
    ///
    /// fn images(add: &[u8], route: &[u8]) -> Result<(), PacketError> {
    ///     let a=BF16_ADD.authenticate(Kernel::binary(add)?)?;
    ///     let b=U32_ROUTE.authenticate(Kernel::binary(route)?)?;
    ///     let inputs=[&a,&b];
    ///     let visits=&[(0,24), (1,1), (0,12)];
    ///     let layout=KernelWindow::pack(&inputs, &[visits], WindowPacking::Uniform32)?;
    ///     for (members, window) in &layout {
    ///         let first = window.entry(inputs[members[0]])?;
    ///         // Stage first once and bind all these entries to that same slot.
    ///         for &index in members {
    ///             assert_eq!(window.entry(inputs[index])?.image(), first.image());
    ///         }
    ///     }
    ///     Ok(())
    /// }
    /// ```
    pub fn pack(
        kernels: &[&Authenticated<'_>],
        lists: &[&[(usize, u32)]],
        policy: WindowPacking,
    ) -> Result<Vec<(Vec<usize>, Self)>, Error> {
        if kernels.is_empty() || lists.is_empty() {
            return Err(Error::Empty);
        }
        let mut calls = 0usize;
        for &list in lists {
            calls = calls.checked_add(list.len()).ok_or(Error::Length)?;
            if calls > usize::MAX / 2 {
                return Err(Error::Length);
            }
            if list.is_empty()
                || list
                    .iter()
                    .any(|&(i, n)| i >= kernels.len() || !(1..=TPCS).contains(&n))
            {
                return Err(Error::Job);
            }
        }
        let mut ids = BTreeSet::new();
        let mut sizes = Vec::with_capacity(kernels.len());
        for k in kernels {
            if k.entry.is_some() || !ids.insert(k.digest()) {
                return Err(Error::Job);
            }
            sizes.push(Group {
                size: k.kernel.text().len().next_multiple_of(128),
                full: matches!(k.fetch, Fetch::Full),
                lookup: k.needs_h6,
                fixed: super::super::super::scan::has_absolute_jump(k.kernel.text()),
            });
        }
        let slot = assign(sizes, lists, policy);
        let mut members = BTreeMap::new();
        for (i, group) in slot.into_iter().enumerate() {
            members.entry(group).or_insert_with(Vec::new).push(i);
        }
        let mut packed = Vec::new();
        for indices in members.into_values().filter(|x| x.len() > 1) {
            let mut layout = Vec::with_capacity(indices.len());
            let mut off = 0;
            for &i in &indices {
                layout.push((off, kernels[i]));
                off += kernels[i].kernel.text().len().next_multiple_of(128) as u32;
            }
            packed.push((indices, Self::extended(&layout)?));
        }
        Ok(packed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Replay a hypothetical grouping from scratch. This model does not
    // share the prefix or boundary logic of the one-pass scorer.
    fn replay(lists: &[&[(usize, u32)]], slots: &[usize]) -> usize {
        let mut total = 0;
        for &row in lists {
            let mut held = [None; 24];
            let mut previous = None;
            let mut last = None;
            for &(i, active) in row {
                let slot = Some(slots[i]);
                let same_id = last.filter(|&(id, _)| id == i);
                if previous != slot || same_id.is_some_and(|(_, n)| active > n) {
                    held.fill(None);
                }
                let changed = same_id.is_some_and(|(_, n)| n != active);
                last = Some((i, active));
                previous = slot;
                let ranks = &mut held[..active as usize];
                if changed || ranks.iter().any(|&id| id != slot) {
                    total += 1;
                    ranks.fill(slot);
                }
            }
        }
        total
    }

    #[test]
    fn merged_cost_matches_each_pair_replayed_from_empty() {
        // A later launch in a slot can overwrite the hottest prefix. To
        // model the conservative command policy, evict the entire prior
        // slot on every switch, even when only one worker needs the new one.
        let mut seed = 31u32;
        for _ in 0..128 {
            let mut order = Vec::new();
            for _ in 0..64 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                order.push(((seed >> 24) as usize % 7, 1 + ((seed >> 8) % 24)));
            }
            let profile = [&order[..13], &order[13..43], &order[43..]];
            for slots in [[0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 0, 3, 2]] {
                let (calls, savings) = score(&profile, &slots);
                let full = replay(&profile, &slots);
                assert_eq!(calls.iter().sum::<usize>(), full);
                for i in 0..slots.len() {
                    for j in i + 1..slots.len() {
                        let merged = slots.map(|x| if x == j { i } else { x });
                        let saved = savings.get(&(i, j)).map_or(0, |v| v.saved);
                        assert_eq!(full - replay(&profile, &merged), saved);
                    }
                }
            }
        }
    }
}
