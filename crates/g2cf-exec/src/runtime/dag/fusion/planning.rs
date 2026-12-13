// SPDX-License-Identifier: MIT OR Apache-2.0
//! Arbitrary valid input orders. Keep the bindings and data identical
//! between the adjacent and non-adjacent algorithms.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::runtime::dag) enum Matchup {
    Reorder,
    VsFast,
    VsTrains,
    VsPlanned,
}

impl Matchup {
    pub(in crate::runtime::dag) fn plans(
        self,
        s: &mut DagSession,
        bind: impl Fn(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<[PreparedDag; 2]> {
        Ok(match self {
            Self::Reorder => [s.prepare_independent(&bind)?, s.prepare_planned(bind)?],
            Self::VsTrains => [
                s.prepare_tpc_trains(&bind)?,
                s.prepare_planned_fast_sync(bind)?,
            ],
            Self::VsFast => [
                s.prepare_fast_sync(&bind)?,
                s.prepare_planned_fast_sync(bind)?,
            ],
            Self::VsPlanned => [
                s.prepare_planned(&bind)?,
                s.prepare_planned_fast_sync(bind)?,
            ],
        })
    }

    pub(in crate::runtime::dag) fn labels(self) -> [&'static str; 2] {
        match self {
            Self::Reorder => ["adjacent", "planned"],
            Self::VsTrains => ["tpc-trains", "planned-fast-sync"],
            Self::VsFast => ["fast-sync", "planned-fast-sync"],
            Self::VsPlanned => ["planned", "planned-fast-sync"],
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Case {
    // A bank of products followed by all adds, then all consumers.
    Stages,
    // A dependent TPC chain with a separate matrix reader of each result.
    Readers,
    // Two products share an input. Only the second gates the add.
    Forks,
}

impl Case {
    fn bind(self, f: &Fixture<'_>, b: &DagBinder<'_>, n: usize) -> Result<Vec<Node>> {
        let mut nodes = Vec::new();
        match self {
            Self::Stages => {
                for i in 0..n {
                    nodes.push(Node {
                        op: f.product(i, n + i)?,
                        after: vec![],
                    });
                }
                for i in 0..n {
                    nodes.push(Node {
                        op: f.add(b, n + i, 2 * n + i, 1 + i % 3, i == 0)?,
                        after: vec![i],
                    });
                }
                for i in 0..n {
                    nodes.push(Node {
                        op: f.product(2 * n + i, 3 * n + i)?,
                        after: vec![n + i],
                    });
                }
            }
            Self::Readers => {
                for i in 0..n {
                    nodes.push(Node {
                        op: f.add(b, i, i + 1, 1 + i % 3, i == 0)?,
                        after: i.checked_sub(1).map(|j| 2 * j).into_iter().collect(),
                    });
                    nodes.push(Node {
                        op: f.product(i + 1, n + i + 1)?,
                        after: vec![2 * i],
                    });
                }
            }
            Self::Forks => {
                for i in 0..n {
                    let j = 3 * i;
                    for dst in [j + 1, j + 2] {
                        nodes.push(Node {
                            op: f.product(j, dst)?,
                            after: j.checked_sub(1).into_iter().collect(),
                        });
                    }
                    nodes.push(Node {
                        op: f.add(b, j + 2, j + 3, 1 + i % 3, i == 0)?,
                        after: vec![j + 1],
                    });
                }
            }
        }
        Ok(nodes)
    }

    fn trial(self, f: &Fixture<'_>, n: usize, seed: usize) -> (Vec<u8>, Vec<u8>) {
        let mut reference = vec![0xa5; f.rows.bytes() as usize];
        let mut row = |id: usize, src: usize, shift: usize, bias: usize| {
            for (j, v) in reference[id * PITCH + GUARD..(id + 1) * PITCH - GUARD]
                .chunks_exact_mut(2)
                .enumerate()
            {
                let col = (j + shift) % COLS;
                let input = 1 + (seed * 7 + src * 37 + j / COLS * 13 + col * 31) % 97;
                v.copy_from_slice(&bits(input + bias).to_le_bytes());
            }
        };
        let mut bias = 0;
        row(0, 0, 0, 0);
        for i in 0..n {
            let add = 1 + i % 3;
            match self {
                Self::Stages => {
                    row(i, i, 0, 0);
                    row(n + i, i, 1, 0);
                    row(2 * n + i, i, 1, add);
                    row(3 * n + i, i, 2, add);
                }
                Self::Readers => {
                    row(i + 1, 0, 0, bias + add);
                    row(n + i + 1, 0, 1, bias + add);
                }
                Self::Forks => {
                    row(3 * i + 1, 0, i + 1, bias);
                    row(3 * i + 2, 0, i + 1, bias);
                    row(3 * i + 3, 0, i + 1, bias + add);
                }
            }
            bias += add;
        }
        let mut poison = reference.clone();
        let sources = if matches!(self, Self::Stages) { n } else { 1 };
        poison[sources * PITCH..].fill(0xa5);
        (poison, reference)
    }

    fn compare(
        self,
        s: &mut DagSession,
        f: &Fixture<'_>,
        n: usize,
        reverse: bool,
        matchup: Matchup,
    ) -> Result<()> {
        let bind = |b: &DagBinder<'_>| self.bind(f, b, n);
        let plans = matchup.plans(s, bind)?;
        let planned = &plans[1];
        let groups = planned.schedule_report().ok_or("missing planner report")?;
        let lists = n.div_ceil(8);
        let (wds, mut workers, matched) = match self {
            Self::Stages => (
                2 * n,
                [4 * n + 24 * lists, 26 * n],
                planned.fused_chains() == n,
            ),
            Self::Readers => (
                n,
                [26 * n, 2 * n + 24 * lists],
                planned.tpc_train_lengths().len() == lists,
            ),
            Self::Forks => (
                2 * n,
                [28 * n, 28 * n - 2 * (n - 1)],
                planned.fused_chains() == n - 1
                    && groups.branches.len() == n - 1
                    && planned.independent_pairs() == 0
                    && groups.order().eq(0..3 * n),
            ),
        };
        if matchup == Matchup::VsPlanned {
            workers[0] = workers[1];
        }
        if !matched
            || (matchup != Matchup::VsPlanned && plans[0].fused_chains() != 0)
            || (matchup == Matchup::VsPlanned && plans[0].schedule_report() != Some(groups))
            || !matches!(self, Self::Forks)
                && groups.validated_order.iter().copied().eq(groups.order())
        {
            return Err(format!("unexpected schedule {self:?} {groups:?}").into());
        }
        println!(
            "{self:?} n={n} CG={:?} pages={:?} chains={} pairs={} trains={:?}",
            plans.each_ref().map(PreparedDag::increments),
            plans.each_ref().map(PreparedDag::command_pages),
            planned.fused_chains(),
            planned.independent_pairs(),
            planned.tpc_train_lengths()
        );
        Comparison {
            labels: matchup.labels(),
            rows: f.rows,
            pitch: PITCH,
            workers,
            mme_wds: wds as u32,
            timed: n > 2,
            reverse,
        }
        .run(s, &plans, |seed| self.trial(f, n, seed))?;
        for p in plans {
            s.verify_program(&p)?;
            s.release(p)?;
        }
        println!("PASS {self:?} n={n} all intermediates, outputs, guards and counters");
        Ok(())
    }
}

/// Compare the same authenticated launches under both scheduling policies.
/// The two-node-width cases verify all three transformations before timing.
pub fn planned_sweep(path: &Path, reverse: bool) -> Result<()> {
    let config = DagConfig {
        shared_bytes: 2 << 20,
        ..DagConfig::default()
    };
    sweep(path, config, 4 * Dag::MAX_CHAINS, |s, f| {
        for n in [2, Dag::MAX_CHAINS] {
            for case in [Case::Stages, Case::Readers, Case::Forks] {
                case.compare(s, f, n, reverse, Matchup::Reorder)?;
            }
        }
        Ok(())
    })
}

/// Isolate each contribution by comparing the combined policy against
/// both individual optimizations with the same launches and data.
pub fn planned_sync_sweep(path: &Path, reverse: bool) -> Result<()> {
    let config = DagConfig {
        shared_bytes: 4 << 20,
        ..DagConfig::default()
    };
    sweep(path, config, branches::ROWS, |s, f| {
        for matchup in [Matchup::VsFast, Matchup::VsPlanned] {
            for n in [2, Dag::MAX_CHAINS] {
                for case in [Case::Stages, Case::Readers, Case::Forks] {
                    case.compare(s, f, n, reverse, matchup)?;
                }
            }
            branches::compare(s, f, reverse, matchup)?;
        }
        Ok(())
    })
}
