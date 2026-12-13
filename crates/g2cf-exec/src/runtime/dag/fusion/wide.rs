// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compare both schedulers on repeated forks. Each successor takes all
//! preceding outputs as control inputs, including the last TPC in a list.
use super::*;
use crate::packets::dag::WorkKind;

// Keep even the unpaired eight-by-eight control below 128 credits.
const STAGES: usize = 10;
const WIDTH: usize = 8;
const INPUTS: usize = WIDTH + 1;
const ROWS: usize = INPUTS + 2 * WIDTH * STAGES;

#[derive(Clone, Copy, Debug)]
enum Matrix {
    Separate(usize),
    Columns { fp32: bool },
    Reduction { fp32: bool },
}

impl Matrix {
    fn products(self) -> usize {
        if let Self::Separate(n) = self { n } else { 1 }
    }

    fn wds(self) -> usize {
        if let Self::Separate(n) = self { n } else { 2 }
    }
}

#[derive(Clone, Copy, Debug)]
struct Case {
    m: Matrix,
    adds: usize,
    stages: usize,
    tpc_first: bool,
}

impl Case {
    fn bind(
        self,
        f: &Fixture<'_>,
        b: &DagBinder<'_>,
        weights: ResidentBuffer,
    ) -> Result<Vec<Node>> {
        let mut nodes = Vec::new();
        let mut after = Vec::new();
        for i in 0..self.stages {
            let first = nodes.len();
            let input = if i == 0 { WIDTH } else { INPUTS + first - 1 };
            let t = first + if self.tpc_first { 0 } else { self.m.products() };
            let dest = INPUTS + first;
            for j in 0..self.m.products() {
                let op = match self.m {
                    Matrix::Separate(_) => f.product(j, dest + j)?,
                    Matrix::Reduction { fp32 } | Matrix::Columns { fp32 } => {
                        // Reference encoder supplies both storage precisions,
                        // either as ordinary column tiles or one reduction.
                        let arm = 2 * usize::from(fp32)
                            + usize::from(matches!(self.m, Matrix::Reduction { .. }));
                        super::super::compact::reduction::product(
                            1,
                            f.row(i % WIDTH)?,
                            weights.span(),
                            f.row(dest)?,
                            arm,
                        )?
                    }
                };
                nodes.push(Node {
                    op,
                    after: after.clone(),
                });
            }
            let output = dest + self.m.products();
            for j in 0..self.adds {
                let op = f.add(
                    b,
                    if j == 0 { input } else { output + j - 1 },
                    output + j,
                    1 + j % 2,
                    i == 0 && j == 0,
                )?;
                nodes.push(Node {
                    op,
                    after: if j == 0 {
                        after.clone()
                    } else {
                        vec![t + j - 1]
                    },
                });
            }
            if self.tpc_first {
                nodes[first..].rotate_left(self.m.products());
            }
            after = (first..nodes.len()).collect();
        }
        Ok(nodes)
    }

    fn trial(self, seed: usize) -> (Vec<u8>, Vec<u8>) {
        let mut expected = vec![0xa5; ROWS * PITCH];
        let value = |row: usize, col: usize| 1 + (row * 11 + seed * 7 + col * 17 + col / 83) % 47;
        let mut write = |row: usize, j: usize, v: usize, fp32: bool| {
            assert!(v <= 256);
            let pos = row * PITCH + GUARD + j * if fp32 { 4 } else { 2 };
            if fp32 {
                expected[pos..pos + 4].copy_from_slice(&(v as f32).to_le_bytes());
            } else {
                expected[pos..pos + 2].copy_from_slice(&bits(v).to_le_bytes());
            }
        };
        for r in 0..INPUTS {
            for j in 0..WORDS {
                write(r, j, value(r, j), false);
            }
        }
        let mut row = INPUTS;
        let mut bias = 0;
        for i in 0..self.stages {
            match self.m {
                Matrix::Separate(count) => {
                    for r in 0..count {
                        for j in 0..WORDS {
                            let source = j / COLS * COLS + (j + 1) % COLS;
                            write(row, j, value(r, source), false);
                        }
                        row += 1;
                    }
                }
                Matrix::Columns { fp32 } | Matrix::Reduction { fp32 } => {
                    for j in 0..2048 {
                        write(
                            row,
                            j,
                            value(i % WIDTH, j) + value(i % WIDTH, 2048 + j),
                            fp32,
                        );
                    }
                    row += 1;
                }
            }
            for j in 0..self.adds {
                bias += 1 + j % 2;
                for k in 0..WORDS {
                    write(row, k, value(WIDTH, k) + bias, false);
                }
                row += 1;
            }
        }
        let mut input = expected.clone();
        input[INPUTS * PITCH..].fill(0xa5);
        (input, expected)
    }

    fn compare(
        self,
        s: &mut DagSession,
        f: &Fixture<'_>,
        weights: ResidentBuffer,
        reverse: bool,
    ) -> Result<()> {
        let bind = |b: &DagBinder<'_>| self.bind(f, b, weights);
        let plans = [
            s.prepare_planned_fast_sync(bind)?,
            s.prepare_wide_pairs(bind)?,
        ];
        let report = plans[1].schedule_report().ok_or("missing wide schedule")?;
        let count = self.stages;
        let separate = match self.m {
            Matrix::Separate(n) => n,
            Matrix::Reduction { .. } => 1,
            Matrix::Columns { .. } => 2,
        };
        // The control may gather TPC work across adjacent forks.
        let lists = count * self.adds
            - plans[0]
                .tpc_train_lengths()
                .iter()
                .map(|&size| usize::from(size) - 1)
                .sum::<usize>();
        let workers = [24 * lists + 2 * separate * count, 26 * count];
        if plans[1].independent_pairs() != count
            || plans[1].increments() >= plans[0].increments()
            || report.groups.len() != count
            || report.groups.iter().any(|g| {
                g.nodes.len() != self.adds + self.m.products()
                    || match (self.m, g.kind) {
                        (Matrix::Reduction { .. }, WorkKind::IndependentReduction { .. }) => false,
                        (
                            Matrix::Separate(_) | Matrix::Columns { .. },
                            WorkKind::IndependentRun {
                                products,
                                descriptors,
                                ..
                            },
                        ) => products != self.m.products() || descriptors as usize != self.m.wds(),
                        _ => true,
                    }
            })
        {
            return Err(format!("unexpected pairing {self:?} {report:?}").into());
        }
        println!(
            "WIDE {self:?} CG={:?} pages={:?} pairs={:?}",
            plans.each_ref().map(PreparedDag::increments),
            plans.each_ref().map(PreparedDag::command_pages),
            plans.each_ref().map(PreparedDag::independent_pairs)
        );
        Comparison {
            labels: ["planned-fast-sync", "wide-pairs"],
            rows: f.rows,
            pitch: PITCH,
            workers,
            mme_wds: (count * self.m.wds()) as u32,
            timed: count > 1,
            reverse,
        }
        .run(s, &plans, |step| self.trial(step))?;
        for p in plans {
            s.verify_program(&p)?;
            s.release(p)?;
        }
        Ok(())
    }
}

/// Compare like-for-like stock work, including ordinary tiles and
/// unsplittable BF16 and FP32 stores. Check every output on each arm.
pub fn wide_pair_sweep(path: &Path, reverse: bool) -> Result<()> {
    use Matrix::*;
    let config = DagConfig {
        shared_bytes: 8 << 20,
        ..DagConfig::default()
    };
    sweep(path, config, ROWS, |s, f| {
        let weights = s.alloc_hbm(16 << 20)?;
        let mut bytes = vec![0; 16 << 20];
        for i in 0..4096 {
            let pos = (i * 2048 + i % 2048) * 2;
            bytes[pos..pos + 2].copy_from_slice(&bits(1).to_le_bytes());
        }
        s.upload(weights, &bytes)?;
        if s.download(weights)? != bytes {
            return Err("wide bank upload".into());
        }
        for stages in [1, STAGES] {
            for (m, adds, tpc_first) in [
                (Separate(2), 1, false),
                (Separate(4), 4, true),
                (Separate(8), 8, false),
                (Columns { fp32: false }, 4, false),
                (Columns { fp32: true }, 8, true),
                (Reduction { fp32: false }, 4, true),
                (Reduction { fp32: true }, 8, false),
            ] {
                Case {
                    m,
                    adds,
                    stages,
                    tpc_first,
                }
                .compare(s, f, weights, reverse)?;
            }
        }
        if s.download(weights)? != bytes {
            return Err("wide bank changed".into());
        }
        Ok(())
    })
}
