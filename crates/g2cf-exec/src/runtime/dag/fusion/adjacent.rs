// SPDX-License-Identifier: MIT OR Apache-2.0
//! Each stage rotates the previous TPC result and increments the previous
//! matrix result. Only the serialization *within* each stage is optional.
use super::*;

const MAX_PAIRS: usize = 64;

impl Fixture<'_> {
    fn adjacent(
        &self,
        b: &DagBinder<'_>,
        count: usize,
        matrix_first: bool,
        overlap: bool,
    ) -> Result<Vec<Node>> {
        let mut nodes = Vec::with_capacity(2 * count);
        let mut hints = Vec::new();
        for stage in 0..count {
            let i = 2 * stage;
            let add = self.add(b, i + 1, i + 2, 2, stage == 0)?;
            let shift = self.product(i, i + 3)?;
            let [left, right] = if matrix_first {
                [shift, add]
            } else {
                [add, shift]
            };
            nodes.push(Node {
                op: left,
                after: i.checked_sub(1).into_iter().collect(),
            });
            let mut after = Vec::new();
            if overlap {
                hints.push(i + 1);
            } else {
                after.push(i);
            }
            nodes.push(Node { op: right, after });
        }
        if overlap {
            b.with_adjacent_pairs(nodes, &hints)
        } else {
            b.with_data_dependencies(nodes)
        }
    }
}

fn trial(count: usize, seed: usize) -> (Vec<u8>, Vec<u8>) {
    let mut expected = vec![0xa5; 2 * (MAX_PAIRS + 1) * PITCH];
    for (index, row) in expected
        .chunks_exact_mut(PITCH)
        .take(2 * (count + 1))
        .enumerate()
    {
        let stage = index / 2;
        let lane = index % 2;
        let origin = lane ^ (stage % 2);
        let shifts = (stage + lane) / 2;
        let bias = 2 * (stage - shifts);
        for (j, v) in row[GUARD..PITCH - GUARD].chunks_exact_mut(2).enumerate() {
            let col = (j + shifts) % COLS;
            let input = 1 + (seed * 7 + origin * 41 + j / COLS * 13 + col * 31) % 97;
            v.copy_from_slice(&bits(input + bias).to_le_bytes());
        }
    }
    let mut upload = expected.clone();
    upload[2 * PITCH..].fill(0xa5);
    (upload, expected)
}

/// Match caller-serialized and adjacent-pair schedules on stock workers.
/// Each comparison uses identical alternating products, inputs and outputs.
pub fn adjacent_sweep(path: &Path, reverse: bool) -> Result<()> {
    sweep(path, DagConfig::default(), 2 * (MAX_PAIRS + 1), |s, f| {
        for count in [2, 8, 16, 33, MAX_PAIRS] {
            for matrix_first in [false, true] {
                let bind =
                    |overlap| move |b: &DagBinder<'_>| f.adjacent(b, count, matrix_first, overlap);
                let plans = if reverse {
                    let candidate = s.prepare_mixed_pipeline(bind(true))?;
                    [s.prepare_mixed_pipeline(bind(false))?, candidate]
                } else {
                    [
                        s.prepare_mixed_pipeline(bind(false))?,
                        s.prepare_mixed_pipeline(bind(true))?,
                    ]
                };
                for p in &plans {
                    if p.tpc_train_lengths() != [count as u8]
                        || p.window_increments() != [1]
                        || p.counters() != [0, 0]
                    {
                        return Err("unexpected adjacent pair plan".into());
                    }
                }
                let order = if matrix_first { "matrix" } else { "add" };
                Comparison {
                    labels: ["serial", "paired"],
                    rows: f.rows,
                    pitch: PITCH,
                    workers: [26; 2],
                    mme_wds: count as u32,
                    timed: true,
                    reverse,
                }
                .run_with_samples(
                    s,
                    &plans,
                    |step| trial(count, step),
                    |step, host, drain| {
                        println!(
                            "ADJACENT {order} {count} {step} {} {} {} {}",
                            host[0].as_nanos(),
                            host[1].as_nanos(),
                            drain[0].as_nanos(),
                            drain[1].as_nanos()
                        );
                    },
                )?;
                println!(
                    "PASS adjacent first={order} pairs={count} pages={}/{} CG=1",
                    plans[0].command_pages(),
                    plans[1].command_pages()
                );
                for p in plans {
                    s.verify_program(&p)?;
                    s.release(p)?;
                }
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn analytic_reference_matches_each_crossed_stage() {
        let (upload, expected) = trial(MAX_PAIRS, 41);
        let row = |i: usize| i * PITCH + GUARD;
        for stage in 0..=MAX_PAIRS {
            for lane in 0..2 {
                let i = 2 * stage + lane;
                for j in 0..WORDS {
                    let at = row(i) + j * 2;
                    let word = &expected[at..at + 2];
                    if stage == 0 {
                        assert_eq!(word, &upload[at..at + 2]);
                        continue;
                    }
                    assert_eq!(&upload[at..at + 2], &[0xa5; 2]);
                    let prev = row(2 * (stage - 1) + (1 - lane));
                    if lane == 0 {
                        let src = prev + 2 * j;
                        let before = u16::from_le_bytes(expected[src..src + 2].try_into().unwrap());
                        let value = f32::from_bits(u32::from(before) << 16);
                        assert_eq!(word, bits(value as usize + 2).to_le_bytes());
                    } else {
                        let src = prev + 2 * (j / COLS * COLS + (j + 1) % COLS);
                        assert_eq!(word, &expected[src..src + 2]);
                    }
                }
            }
        }
    }
}
