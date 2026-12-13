// SPDX-License-Identifier: MIT OR Apache-2.0
//! A pair of disjoint matrix writers, one complete TPC join and
//! several readers. Different rotations distinguish both halves.
use super::*;
use crate::arena::Span;

const STAGES: usize = 8;
pub(super) const ROWS: usize = 2 * (1 + STAGES * FIELDS);
const FIELDS: usize = 7;
const STRIDE: usize = 2 * PITCH;
const HALF: usize = 2 * WORDS;

fn field(i: usize) -> usize {
    i * STRIDE + GUARD
}

pub(in crate::runtime::dag) struct BranchStage<'a> {
    pub input: Span,
    pub constant: Span,
    pub outputs: [Span; FIELDS],
    pub banks: [ResidentBuffer; 2],
    pub add: (StagedKernel, &'a Authenticated<'a>),
}

impl BranchStage<'_> {
    pub(in crate::runtime::dag) fn append(
        self,
        b: &DagBinder<'_>,
        nodes: &mut Vec<Node>,
        incoming: Vec<usize>,
        prefetch: bool,
    ) -> Result<()> {
        let j = nodes.len();
        let [base, shifted] = self.banks;
        let [a, plus, halves, joined, left, right, control] = self.outputs;
        let product =
            |src: Span, dst: Span, bank: ResidentBuffer, rows: u32, after| -> Result<Node> {
                Ok(Node {
                    op: Operation::Gemm(Gemm::contiguous(
                        rows,
                        512,
                        512,
                        Input::Bf16,
                        src.address(),
                        bank.address(),
                        dst.address(),
                    )?),
                    after,
                })
            };
        let add = |src: Span, dst: Span, rows: u32, bias: usize, first, after| -> Result<Node> {
            let dims = [128, 4 * rows];
            let t = b.tpc_launch(
                self.add.0,
                self.add.1,
                &[Tensor::dense(src, &dims)?, Tensor::dense(dst, &dims)?],
                &[u32::from(bits(bias))],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, 4 * rows, 1, 1, 1],
                    box_size: [1, rows / 4, 1, 1, 1],
                    first_tpc: 0,
                },
                if first {
                    Cache::Prefetch
                } else {
                    Cache::Resident
                },
            )?;
            Ok(Node {
                op: Operation::Tpc(t),
                after,
            })
        };
        nodes.extend([
            product(self.input, a, base, 8, incoming)?,
            add(a, plus, 8, 1, prefetch, vec![j])?,
            product(plus, halves.subspan(0, HALF as u64)?, base, 8, vec![j + 1])?,
            product(
                plus,
                halves.subspan(HALF as u64, HALF as u64)?,
                shifted,
                8,
                vec![j + 1],
            )?,
            add(halves, joined, 16, 2, false, vec![j + 2, j + 3])?,
            product(joined, left, base, 16, vec![j + 4])?,
            product(joined, right, shifted, 16, vec![j + 4])?,
            product(self.constant, control, shifted, 8, vec![j + 4])?,
        ]);
        Ok(())
    }
}

pub(in crate::runtime::dag) fn shifted_bank(
    s: &mut DagSession,
) -> Result<(ResidentBuffer, Vec<u8>)> {
    let other = s.alloc_hbm((COLS * COLS * 2) as u64)?;
    let mut bank = vec![0; other.bytes() as usize];
    for c in 0..COLS {
        let i = ((c + 3) % COLS * COLS + c) * 2;
        bank[i..i + 2].copy_from_slice(&bits(1).to_le_bytes());
    }
    s.upload(other, &bank)?;
    if s.download(other)? != bank {
        return Err("secondary bank upload mismatch".into());
    }
    Ok((other, bank))
}

fn bind(f: &Fixture<'_>, b: &DagBinder<'_>, other: ResidentBuffer, n: usize) -> Result<Vec<Node>> {
    let mut nodes = Vec::new();
    let part = |id, halves| f.rows.subspan(field(id) as u64, (halves * HALF) as u64);
    let constant = part(0, 1)?;
    let mut input = constant;
    for stage in 0..n {
        let i = stage * FIELDS;
        let j = nodes.len();
        let incoming = if stage == 0 {
            vec![]
        } else {
            vec![j - 3, j - 2]
        };
        BranchStage {
            input,
            constant,
            outputs: [
                part(i + 1, 1)?,
                part(i + 2, 1)?,
                part(i + 3, 2)?,
                part(i + 4, 2)?,
                part(i + 5, 2)?,
                part(i + 6, 2)?,
                part(i + 7, 1)?,
            ],
            banks: [f.matrix, other],
            add: (f.code, f.kernel),
        }
        .append(b, &mut nodes, incoming, stage == 0)?;
        input = part(i + 5, 1)?;
    }
    Ok(nodes)
}

fn trial(bytes: usize, n: usize, seed: usize) -> (Vec<u8>, Vec<u8>) {
    let mut expected = vec![0xa5; bytes];
    let mut write = |id: usize, half: usize, shift: usize, bias: usize| {
        let start = field(id) + half * HALF;
        for (j, dst) in expected[start..start + HALF]
            .chunks_exact_mut(2)
            .enumerate()
        {
            let value = 1 + (seed * 7 + j / COLS * 13 + ((j + shift) % COLS) * 31) % 97 + bias;
            dst.copy_from_slice(&bits(value).to_le_bytes());
        }
    };
    write(0, 0, 0, 0);
    for stage in 0..n {
        let (i, s, x) = (stage * FIELDS, 3 * stage, 3 * stage);
        write(i + 1, 0, s + 1, x);
        write(i + 2, 0, s + 1, x + 1);
        for (h, shift) in [s + 2, s + 4].into_iter().enumerate() {
            write(i + 3, h, shift, x + 1);
            write(i + 4, h, shift, x + 3);
            write(i + 5, h, shift + 1, x + 3);
            write(i + 6, h, shift + 3, x + 3);
        }
        write(i + 7, 0, 3, 0);
    }
    let mut poison = expected.clone();
    poison[STRIDE..].fill(0xa5);
    (poison, expected)
}

/// Compare checked joins and forks to independent matching on stock firmware.
pub fn branch_sweep(path: &Path, reverse: bool) -> Result<()> {
    let config = DagConfig {
        shared_bytes: 4 << 20,
        ..DagConfig::default()
    };
    sweep(path, config, ROWS, |s, f| {
        compare(s, f, reverse, Matchup::Reorder)
    })
}

pub(super) fn compare(
    s: &mut DagSession,
    f: &Fixture<'_>,
    reverse: bool,
    matchup: Matchup,
) -> Result<()> {
    let (other, bank) = shifted_bank(s)?;
    for n in [1, 2, STAGES] {
        let build = |b: &DagBinder<'_>| bind(f, b, other, n);
        let plans = matchup.plans(s, build)?;
        let r = plans[1].schedule_report().ok_or("missing branch report")?;
        let both = matchup == Matchup::VsPlanned;
        if plans[0].fused_chains() != if both { 2 * n } else { 0 }
            || both && plans[0].schedule_report() != Some(r)
            || plans[1].fused_chains() != 2 * n
            || r.branches.len() != 2 * n
            || !r.blocked_chains.is_empty()
            || !r.order().eq(0..8 * n)
            || plans
                .iter()
                .any(|p| p.independent_pairs() != 0 || !p.tpc_train_lengths().is_empty())
            || plans[1].increments() > plans[0].increments()
        {
            return Err(format!("unexpected branch plan {r:?}").into());
        }
        println!(
            "Branches n={n} CG={:?} SOB={:?} pages={:?} forks={} joins={n}",
            plans.each_ref().map(PreparedDag::increments),
            plans.each_ref().map(PreparedDag::counters),
            plans.each_ref().map(PreparedDag::command_pages),
            r.branches.len()
        );
        Comparison {
            labels: matchup.labels(),
            rows: f.rows,
            pitch: STRIDE,
            workers: [if both { 56 * n } else { 60 * n }, 56 * n],
            mme_wds: 6 * n as u32,
            timed: n == STAGES,
            reverse,
        }
        .run(s, &plans, |seed| trial(f.rows.bytes() as usize, n, seed))?;
        for p in plans {
            s.verify_program(&p)?;
            s.release(p)?;
        }
        println!("PASS {n} stages, all rotation outputs, guards, markers and counters");
    }
    if s.download(other)? != bank {
        return Err("secondary bank changed".into());
    }
    Ok(())
}
