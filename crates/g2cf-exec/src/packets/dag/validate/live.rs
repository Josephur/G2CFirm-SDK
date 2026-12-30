// SPDX-License-Identifier: MIT OR Apache-2.0
//! The views that a node can still conflict with, by address, and the
//! ancestors of each node. Both keep the checks of a graph of thousands of
//! nodes from comparing every node with all nodes before it.
use super::*;
use std::{cmp::Reverse, collections::BinaryHeap};

/// One row of bits per node.
pub(super) struct Ancestors {
    words: usize,
    bits: Vec<u64>,
}

impl Ancestors {
    pub(super) fn new(nodes: usize) -> Self {
        let words = nodes.div_ceil(64);
        Self {
            words,
            bits: vec![0; words * nodes],
        }
    }

    pub(super) fn has(&self, node: usize, ancestor: usize) -> bool {
        self.bits[node * self.words + ancestor / 64] >> (ancestor % 64) & 1 != 0
    }

    /// Mark a direct parent. Returns whether it was marked before.
    pub(super) fn mark(&mut self, node: usize, parent: usize) -> bool {
        let word = &mut self.bits[node * self.words + parent / 64];
        let bit = 1 << (parent % 64);
        std::mem::replace(word, *word | bit) & bit != 0
    }

    /// Add `parent`, whose own row is complete, with all of its ancestors.
    pub(super) fn include(&mut self, node: usize, parent: usize) {
        self.mark(node, parent);
        for i in 0..self.words {
            self.bits[node * self.words + i] |= self.bits[parent * self.words + i];
        }
    }
}

/// Topological order that always takes the lowest index that is ready. It
/// ends early at a cycle.
pub(super) fn lowest_first<'a>(n: usize, deps: impl Fn(usize) -> &'a [usize]) -> Vec<usize> {
    let mut waiting: Vec<usize> = (0..n).map(|i| deps(i).len()).collect();
    let mut readers = vec![Vec::new(); n];
    for i in 0..n {
        for &p in deps(i) {
            readers[p].push(i);
        }
    }
    let mut ready: BinaryHeap<_> = (0..n).filter(|&i| waiting[i] == 0).map(Reverse).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(Reverse(i)) = ready.pop() {
        order.push(i);
        for &r in &readers[i] {
            waiting[r] -= 1;
            if waiting[r] == 0 {
                ready.push(Reverse(r));
            }
        }
    }
    order
}

/// Largest end among the live views below each vertex of a binary tree.
/// The leaves follow the first bytes of the views. No live view has end 0.
struct Ends {
    leaves: usize,
    max: Vec<u64>,
}

impl Ends {
    fn new(views: usize) -> Self {
        let leaves = views.next_power_of_two();
        Self {
            leaves,
            max: vec![0; 2 * leaves],
        }
    }

    fn set(&mut self, leaf: usize, end: u64) {
        let mut i = leaf + self.leaves;
        self.max[i] = end;
        while i > 1 {
            i /= 2;
            self.max[i] = self.max[2 * i].max(self.max[2 * i + 1]);
        }
    }

    /// The first live leaf from `from` whose view ends after `start`.
    fn next(&self, from: usize, start: u64) -> Option<usize> {
        if from >= self.leaves {
            return None;
        }
        let mut i = from + self.leaves;
        while self.max[i] <= start {
            // Up to the next subtree on the right.
            while i % 2 == 1 {
                i /= 2;
            }
            if i == 0 {
                return None;
            }
            i += 1;
        }
        while i < self.leaves {
            i = 2 * i + usize::from(self.max[2 * i] <= start);
        }
        Some(i - self.leaves)
    }
}

/// The views of a graph, of which only the live ones are found. A node adds
/// its views after its checks, and an ordered reuse retires older ones.
pub(super) struct Live<'a> {
    /// All views with their nodes, by first byte.
    views: Vec<(usize, &'a Access)>,
    /// The places in `views` of node `i` are `places[first[i]..first[i + 1]]`.
    places: Vec<usize>,
    first: Vec<usize>,
    all: Ends,
    writes: Ends,
}

impl<'a> Live<'a> {
    /// The views of each node. None is live yet.
    pub(super) fn new(nodes: impl Iterator<Item = &'a [Access]>) -> Self {
        let mut first = vec![0];
        let mut views = Vec::new();
        for (id, own) in nodes.enumerate() {
            views.extend(own.iter().map(|v| (id, v)));
            first.push(views.len());
        }
        let mut sorted: Vec<usize> = (0..views.len()).collect();
        sorted.sort_unstable_by_key(|&i| views[i].1.span.address());
        let mut places = vec![0; views.len()];
        for (place, &i) in sorted.iter().enumerate() {
            places[i] = place;
        }
        let count = views.len();
        Self {
            views: sorted.into_iter().map(|i| views[i]).collect(),
            places,
            first,
            all: Ends::new(count),
            writes: Ends::new(count),
        }
    }

    fn hits<'s>(
        &'s self,
        ends: &'s Ends,
        span: Span,
    ) -> impl Iterator<Item = (usize, &'a Access)> + 's {
        let end = span.address() + span.bytes();
        let mut from = 0;
        std::iter::from_fn(move || {
            let place = ends.next(from, span.address())?;
            from = place + 1;
            let hit = *self.views.get(place)?;
            (hit.1.span.address() < end).then_some(hit)
        })
    }

    /// Live views that share a byte with `span`, by first byte.
    pub(super) fn overlapping(&self, span: Span) -> impl Iterator<Item = (usize, &'a Access)> + '_ {
        self.hits(&self.all, span)
    }

    /// The writes among [Self::overlapping].
    pub(super) fn writers(&self, span: Span) -> impl Iterator<Item = (usize, &'a Access)> + '_ {
        self.hits(&self.writes, span)
    }

    pub(super) fn add(&mut self, node: usize) {
        for i in self.first[node]..self.first[node + 1] {
            let place = self.places[i];
            let view = self.views[place].1;
            let end = view.span.address() + view.span.bytes();
            self.all.set(place, end);
            if view.write {
                self.writes.set(place, end);
            }
        }
    }

    /// After an ordered reuse, later operations see only the new contents.
    /// Drop the superseded views that lie inside the plain writes of `node`.
    pub(super) fn retire(&mut self, node: usize) {
        for i in self.first[node]..self.first[node + 1] {
            let view = self.views[self.places[i]].1;
            if !view.write {
                continue;
            }
            let end = view.span.address() + view.span.bytes();
            let mut from = 0;
            while let Some(place) = self.all.next(from, view.span.address()) {
                if self.views[place].1.span.address() >= end {
                    break;
                }
                self.all.set(place, 0);
                self.writes.set(place, 0);
                from = place + 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roll(state: &mut u64, n: usize) -> usize {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 33) as usize % n
    }

    /// Against a plain list of the live views, for views that nest, touch,
    /// coincide and come from the same node.
    #[test]
    fn live_views_match_a_plain_list() {
        let area = Arena::hbm(0x1001_6000_5000_0000, 256).unwrap().backing();
        let mut state = 0x2545_f491_4f6c_dd1d;
        let mut found = 0;
        for round in 0..400 {
            let count = roll(&mut state, 24);
            let size = [4, 40, 200][round % 3];
            let mut access = || {
                let at = roll(&mut state, 250) as u64;
                let bytes = (1 + roll(&mut state, size) as u64).min(256 - at);
                Access {
                    span: area.subspan(at, bytes).unwrap(),
                    write: roll(&mut state, 2) == 0,
                    kind: Element::U32,
                    dense: true,
                    axes: vec![],
                    raw_bytes: false,
                }
            };
            let nodes: Vec<Vec<Access>> = (0..count)
                .map(|i| (0..i % 4).map(|_| access()).collect())
                .collect();
            let probes: Vec<Access> = (0..8).map(|_| access()).collect();
            let mut live = Live::new(nodes.iter().map(Vec::as_slice));
            let mut plain: Vec<(usize, &Access)> = vec![];
            for (id, own) in nodes.iter().enumerate() {
                for probe in &probes {
                    for writes in [false, true] {
                        let key = |(id, a): (usize, &Access)| (a.span.address(), id, a as *const _);
                        let mut want: Vec<_> = plain
                            .iter()
                            .filter(|(_, a)| (a.write || !writes) && a.span.overlaps(probe.span))
                            .map(|&hit| key(hit))
                            .collect();
                        let mut got: Vec<_> = if writes {
                            live.writers(probe.span).map(key).collect()
                        } else {
                            live.overlapping(probe.span).map(key).collect()
                        };
                        assert!(got.is_sorted_by_key(|hit| hit.0));
                        want.sort_unstable();
                        got.sort_unstable();
                        assert_eq!(got, want);
                        found += got.len();
                    }
                }
                if id % 2 == 0 {
                    live.retire(id);
                    plain.retain(|(_, old)| {
                        !own.iter().any(|w| w.write && w.span.overlaps(old.span))
                    });
                }
                live.add(id);
                plain.extend(own.iter().map(|a| (id, a)));
            }
        }
        assert!(found > 10_000, "{found}");
    }

    #[test]
    fn the_lowest_ready_index_comes_first_and_a_cycle_ends_the_order() {
        let mut state = 0x9e37_79b9_7f4a_7c15;
        for _ in 0..300 {
            let n = 1 + roll(&mut state, 90);
            // A hidden order, so that edges also lead to lower indices.
            let mut rank: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                rank.swap(i, roll(&mut state, i + 1));
            }
            let mut deps = vec![vec![]; n];
            let cyclic = roll(&mut state, 4) == 0;
            for _ in 0..2 * n {
                let [a, b] = [0; 2].map(|_| roll(&mut state, n));
                if (cyclic || rank[a] < rank[b]) && !deps[b].contains(&a) {
                    deps[b].push(a);
                }
            }
            let mut ancestors = Ancestors::new(n);
            let mut known = vec![vec![false; n]; n];
            let mut done = vec![false; n];
            let mut want = vec![];
            while let Some(i) = (0..n).find(|&i| !done[i] && deps[i].iter().all(|&p| done[p])) {
                done[i] = true;
                want.push(i);
                for &p in &deps[i] {
                    ancestors.include(i, p);
                    known[i][p] = true;
                    for a in 0..n {
                        known[i][a] |= known[p][a];
                    }
                }
            }
            assert_eq!(lowest_first(n, |i| &deps[i]), want);
            for (i, row) in known.iter().enumerate() {
                assert!((0..n).all(|a| ancestors.has(i, a) == row[a]));
            }
        }
        let mut row = Ancestors::new(65);
        assert!(!row.mark(64, 63) && row.mark(64, 63) && !row.has(63, 64));
    }
}

#[cfg(test)]
mod reach;

#[cfg(test)]
mod writers;

#[cfg(test)]
mod reuse;
