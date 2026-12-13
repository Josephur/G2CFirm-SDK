// SPDX-License-Identifier: MIT OR Apache-2.0
//! Standalone single-tile matrix siblings. Each arm gets the same graph,
//! exact input, command checks and every byte of the guarded SRAM arena.
use super::*;
use crate::packets::dag::WorkKind;
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix};

const MAX: usize = 64;
const STAGES: usize = 20;
const ROWS: usize = MAX + 2;

#[derive(Debug, Clone, Copy)]
enum Case {
    Rotations(usize),
    Halves(BLayout),
}

impl Case {
    fn graph(self, f: &Fixture<'_>, b: &DagBinder<'_>, bank: ResidentBuffer) -> Result<Vec<Node>> {
        let mut nodes = Vec::new();
        match self {
            Self::Rotations(n) => {
                nodes.push(Node {
                    op: f.add(b, 0, 1, 1, true)?,
                    after: vec![],
                });
                for j in 0..n {
                    let op = Operation::Gemm(Gemm::contiguous(
                        64,
                        64,
                        64,
                        Input::Bf16,
                        f.row(1)?.address(),
                        bank.subspan((j * 8192) as u64, 8192)?.address(),
                        f.row(j + 2)?.address(),
                    )?);
                    nodes.push(Node { op, after: vec![0] });
                }
            }
            Self::Halves(layout) => {
                // The producer writes two disjoint (A,B) pairs. Both
                // readers use exact subviews of a single dense output.
                for stage in 0..STAGES {
                    let writer = nodes.len();
                    let row = 1 + stage * 3;
                    nodes.push(Node {
                        op: f.add(b, 0, row, 1, stage == 0)?,
                        after: (writer.saturating_sub(2)..writer).collect(),
                    });
                    for half in 0..2 {
                        let pair = f.row(row)?.subspan((half * 4096) as u64, 4096)?;
                        let a = Bf16Matrix::new(pair.address(), 2048, 64);
                        let b = Bf16Matrix::new(
                            pair.address() + 2048,
                            2048,
                            if layout == BLayout::Kn { 16 } else { 64 },
                        );
                        let c = Fp32Matrix::new(f.row(row + 1 + half)?.address(), 1024, 16);
                        let op = Operation::Fp32(Fp32Gemm::new(16, 64, 16, layout, a, b, c)?);
                        nodes.push(Node {
                            op,
                            after: vec![writer],
                        });
                    }
                }
            }
        }
        Ok(nodes)
    }

    fn trial(self, seed: usize) -> (Vec<u8>, Vec<u8>) {
        let mut expected = vec![0xa5; ROWS * PITCH];
        let address = |i: usize, k: usize| i * PITCH + GUARD + 2 * k;
        let value = |j: usize| 1 + (seed * 7 + j * 13 + j / 64 * 3) % 83;
        let mut put = |row, j, v: u16| {
            let offset = address(row, j);
            expected[offset..offset + 2].copy_from_slice(&v.to_le_bytes());
        };
        match self {
            Self::Rotations(n) => {
                for j in 0..WORDS {
                    put(0, j, bits(value(j)));
                    put(1, j, bits(value(j) + 1));
                    for r in 0..n {
                        let source = j / 64 * 64 + (j + r + 1) % 64;
                        put(r + 2, j, bits(value(source) + 1));
                    }
                }
            }
            Self::Halves(layout) => {
                // Exact sparse products. The add turns -1/0 into 0/1.
                // Give the two weight matrices different nonzero columns.
                let selected = |half: usize, col: usize| (col + 11 * half + seed) % 64;
                for half in 0..2 {
                    for j in 0..1024 {
                        let a = half * 2048 + j;
                        let b = a + 1024;
                        let (k, col) = if layout == BLayout::Kn {
                            (j / 16, j % 16)
                        } else {
                            (j % 64, j / 64)
                        };
                        let active = k == selected(half, col);
                        put(0, a, bits(value(a)));
                        put(0, b, if active { 0 } else { 0xbf80 });
                        for stage in 0..STAGES {
                            put(1 + 3 * stage, a, bits(value(a) + 1));
                            put(1 + 3 * stage, b, bits(usize::from(active)));
                        }
                    }
                    for j in 0..256 {
                        let idx = half * 2048 + (j / 16) * 64 + selected(half, j % 16);
                        for stage in 0..STAGES {
                            let row = 2 + 3 * stage + half;
                            put(row, 2 * j, 0);
                            put(row, 2 * j + 1, bits(value(idx) + 1));
                        }
                    }
                }
            }
        }
        let mut input = expected.clone();
        input[PITCH..].fill(0xa5);
        (input, expected)
    }

    fn compare(
        self,
        s: &mut DagSession,
        f: &Fixture<'_>,
        bank: ResidentBuffer,
        timed: bool,
        reverse: bool,
    ) -> Result<()> {
        let bind = |b: &DagBinder<'_>| self.graph(f, b, bank);
        let mut plans = if reverse {
            [
                s.prepare_wide_pairs(bind)?,
                s.prepare_planned_fast_sync(bind)?,
            ]
        } else {
            [
                s.prepare_planned_fast_sync(bind)?,
                s.prepare_wide_pairs(bind)?,
            ]
        };
        if reverse {
            plans.reverse();
        }
        let (products, lists, adds) = match self {
            Self::Rotations(n) => (n, n.div_ceil(31), 1),
            Self::Halves(_) => (2 * STAGES, STAGES, STAGES),
        };
        let report = plans[1]
            .schedule_report()
            .ok_or("missing matrix schedule")?;
        let widths = report
            .groups
            .iter()
            .filter(|g| matches!(g.kind, WorkKind::MatrixRun | WorkKind::Matrix))
            .map(|g| g.nodes.len())
            .collect::<Vec<_>>();
        let workers = [products, lists].map(|m| m * 2 + 24 * adds);
        println!(
            "MATRIX {self:?} widths={widths:?} credits={:?} pages={:?}",
            plans.each_ref().map(PreparedDag::increments),
            plans.each_ref().map(PreparedDag::command_pages)
        );
        if widths.len() != lists
            || widths.iter().sum::<usize>() != products
            || !report.order().eq(0..products + adds)
            || plans[1].independent_pairs() != 0
            || plans[0].increments() != plans[1].increments() + (products - lists) as u32
            || plans[0].counters() != plans[1].counters()
        {
            return Err("unexpected matrix selection or signal mismatch".into());
        }
        Comparison {
            labels: ["planned-fast-sync", "matrix-runs"],
            rows: f.rows,
            pitch: PITCH,
            workers,
            mme_wds: products as u32,
            timed,
            reverse,
        }
        .run(s, &plans, |i| self.trial(i))?;
        for p in plans {
            s.verify_program(&p)?;
            s.release(p)?;
        }
        Ok(())
    }
}

/// Compare adjacent stock products, including FP32 outputs on two TPC subviews.
pub fn matrix_run_sweep(path: &Path, reverse: bool) -> Result<()> {
    let config = DagConfig {
        shared_bytes: 8 << 20,
        ..DagConfig::default()
    };
    sweep(path, config, ROWS, |s, f| {
        let mut weights = vec![0; MAX * 8192];
        for i in 0..MAX {
            for c in 0..64 {
                let pos = i * 8192 + 2 * (((c + i + 1) % 64) * 64 + c);
                weights[pos..pos + 2].copy_from_slice(&bits(1).to_le_bytes());
            }
        }
        let bank = s.alloc_hbm(weights.len() as u64)?;
        s.upload(bank, &weights)?;
        if s.download(bank)? != weights {
            return Err("initial matrix bank mismatch".into());
        }
        for n in 2..=MAX {
            let timed = matches!(n, 2 | 3 | 4 | 8 | 16 | 31 | 32 | 63);
            Case::Rotations(n).compare(s, f, bank, timed, reverse)?;
        }
        for layout in [BLayout::Kn, BLayout::Nk] {
            Case::Halves(layout).compare(s, f, bank, true, reverse)?;
        }
        if s.download(bank)? != weights {
            return Err("final matrix bank mismatch".into());
        }
        Ok(())
    })
}
