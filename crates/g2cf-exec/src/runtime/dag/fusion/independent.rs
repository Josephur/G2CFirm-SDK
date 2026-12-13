// SPDX-License-Identifier: MIT OR Apache-2.0
//! One publication and one checked drain per arm. Either vary every
//! independent input or cross the two output streams at each new fork.
use super::*;
mod fast_sync;
pub use fast_sync::fast_sync_sweep;

const FORKS: usize = 24;
const WIDTH: usize = 8;
const ROWS: usize = 1 + FORKS * (WIDTH + 1);

#[derive(Clone, Copy, Debug)]
struct Case {
    n: usize,
    width: usize,
    gated: bool,
    tpc_first: bool,
}

impl Case {
    fn inputs(self) -> usize {
        if self.gated { 1 } else { self.n }
    }

    fn bind(self, f: &Fixture<'_>, b: &DagBinder<'_>) -> Result<Vec<Node>> {
        let mut nodes = Vec::new();
        let mut after = Vec::new();
        for i in 0..self.n {
            let first = nodes.len();
            let t = first + usize::from(!self.tpc_first);
            let m = if self.tpc_first {
                first + self.width
            } else {
                first
            };
            let out = self.inputs() + first;
            let (a, x) = if !after.is_empty() {
                (out - 1, out - 1 - self.width)
            } else {
                (i, i)
            };
            nodes.push(Node {
                op: f.product(a, out)?,
                after: after.clone(),
            });
            for j in 0..self.width {
                nodes.push(Node {
                    op: f.add(
                        b,
                        if j == 0 { x } else { out + j },
                        out + j + 1,
                        1 + j % 2,
                        i == 0 && j == 0,
                    )?,
                    after: if j == 0 {
                        after.clone()
                    } else {
                        vec![t + j - 1]
                    },
                });
            }
            if self.tpc_first {
                nodes[first..].rotate_left(1);
            }
            if self.gated {
                after = vec![m, t + self.width - 1];
            }
        }
        Ok(nodes)
    }

    fn trial(self, seed: usize) -> (Vec<u8>, Vec<u8>) {
        let mut data = vec![0xa5; ROWS * PITCH];
        let mut fill = |row: usize, input: usize, (shift, bias): (usize, usize)| {
            let start = row * PITCH + GUARD;
            for (j, word) in data[start..start + 2 * WORDS]
                .chunks_exact_mut(2)
                .enumerate()
            {
                let value = 1
                    + (7 * seed + 11 * input + 13 * (j / COLS) + 31 * ((j + shift) % COLS)) % 97
                    + bias;
                assert!(value <= 256);
                word.copy_from_slice(&bits(value).to_le_bytes());
            }
        };
        for input in 0..self.inputs() {
            fill(input, input, (0, 0));
        }
        let mut m = (0, 0);
        let mut t = (0, 0);
        for i in 0..self.n {
            let input = if self.gated { 0 } else { i };
            let out = self.inputs() + i * (1 + self.width);
            (m, t) = if self.gated { (t, m) } else { ((0, 0), (0, 0)) };
            m.0 += 1;
            fill(out, input, m);
            for j in 0..self.width {
                t.1 += 1 + j % 2;
                fill(out + j + 1, input, t);
            }
        }
        let mut poisoned = data.clone();
        poisoned[self.inputs() * PITCH..].fill(0xa5);
        (poisoned, data)
    }

    fn compare(self, s: &mut DagSession, f: &Fixture<'_>, reverse: bool) -> Result<()> {
        let bind = |b: &DagBinder<'_>| self.bind(f, b);
        let plans = [s.prepare_tpc_trains(bind)?, s.prepare_independent(bind)?];
        let joins = if self.gated { self.n as u32 - 1 } else { 0 };
        let train_lengths = if self.width > 1 {
            vec![self.width as u8; self.n]
        } else {
            vec![]
        };
        for (i, p) in plans.iter().enumerate() {
            let credits = ((2 - i) * self.n) as u32 + (3 - i as u32) * joins;
            if p.independent_pairs() != i * self.n
                || p.fused_chains() != 0
                || p.window_increments() != [credits]
                || p.counters() != [2 * joins, 24 * joins]
                || p.tpc_train_lengths() != train_lengths
                || p.command_pages() + i * joins as usize != plans[0].command_pages()
            {
                return Err(format!("unexpected paired plan {self:?} arm={i}").into());
            }
        }
        println!(
            "{self:?} CG={:?} SOB={:?} pages={}",
            plans.each_ref().map(PreparedDag::increments),
            plans[1].counters(),
            plans[1].command_pages()
        );
        Comparison {
            labels: ["separate", "paired"],
            rows: f.rows,
            pitch: PITCH,
            workers: [26 * self.n; 2],
            mme_wds: self.n as u32,
            timed: self.n > 1,
            reverse,
        }
        .run(s, &plans, |seed| self.trial(seed))?;
        for p in plans {
            s.verify_program(&p)?;
            s.release(p)?;
        }
        println!(
            "PASS {} products and {} adds + guards",
            self.n,
            self.n * self.width
        );
        Ok(())
    }
}

/// Matched uninstrumented runs followed by separate rank-zero and
/// per-worker captures. Change the first arm with `reverse`.
pub fn independent_sweep(path: &Path, reverse: bool) -> Result<()> {
    // Two resident 120-page plans, 180 pages for worker markers,
    // plus a 64 KiB kernel allocation and its alignment.
    let config = DagConfig {
        shared_bytes: 2 << 20,
        ..DagConfig::default()
    };
    sweep(path, config, ROWS, |s, f| {
        for (n, width, gated, tpc_first) in [
            (1, 1, false, false),
            (1, WIDTH, false, true),
            (60, 1, false, false),
            (60, 1, false, true),
            (FORKS, 1, true, true),
            (FORKS, 1, true, false),
            (FORKS, WIDTH, true, false),
            (FORKS, WIDTH, true, true),
        ] {
            Case {
                n,
                width,
                gated,
                tpc_first,
            }
            .compare(s, f, reverse)?;
        }
        Ok(())
    })
}
