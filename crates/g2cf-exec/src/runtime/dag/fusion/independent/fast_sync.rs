// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reuse the stock rotation matrix and guarded fork comparison.
use super::*;
use crate::runtime::dag::fast_sync::{Benchmark, compare_rows};

fn linear(
    s: &mut DagSession,
    f: &Fixture<'_>,
    products: usize,
    adds: usize,
    reverse: bool,
) -> Result<()> {
    let n = products * (1 + adds);
    let product = |i: usize| i.is_multiple_of(1 + adds);
    let trains = products * adds.div_ceil(8);
    println!("LINEAR products={products} adds per run={adds}");
    compare_rows(
        s,
        f.rows,
        PITCH,
        Benchmark {
            independent: false,
            reverse,
            timed: n > 9,
            workers: 2 * products + 24 * trains,
            stock: products as u32,
            routed: 0,
        },
        |b| {
            let mut nodes = Vec::new();
            for i in 0..n {
                let op = if product(i) {
                    f.product(i, i + 1)?
                } else {
                    f.add(b, i, i + 1, 1 + i % 2, i == 1)?
                };
                nodes.push(Node {
                    op,
                    after: i.checked_sub(1).into_iter().collect(),
                });
            }
            Ok(nodes)
        },
        |seed| {
            let mut reference = vec![0xa5; (n + 1) * PITCH];
            let mut shift = 0;
            let mut bias = 0;
            for (row, bytes) in reference.chunks_exact_mut(PITCH).enumerate() {
                if row != 0 {
                    if product(row - 1) {
                        shift += 1;
                    } else {
                        bias += 1 + (row - 1) % 2;
                    }
                }
                for (j, dst) in bytes[GUARD..PITCH - GUARD].chunks_exact_mut(2).enumerate() {
                    let col = (j + shift) % COLS;
                    let value = 1 + (7 * seed + 13 * (j / COLS) + 31 * col) % 97 + bias;
                    assert!(value <= 256);
                    dst.copy_from_slice(&bits(value).to_le_bytes());
                }
            }
            let mut initial = reference.clone();
            initial[PITCH..].fill(0xa5);
            (initial, reference)
        },
    )
}

/// Compare the best applicable stock scheduler against fast synchronization.
pub fn fast_sync_sweep(path: &Path, reverse: bool) -> Result<()> {
    let config = DagConfig {
        shared_bytes: 2 << 20,
        ..DagConfig::default()
    };
    sweep(path, config, ROWS, |s, f| {
        for (products, adds) in [(2, 0), (2, 3), (48, 0), (18, 3)] {
            linear(s, f, products, adds, reverse)?;
        }
        println!("CONNECTED chains={N}");
        compare_rows(
            s,
            f.rows,
            PITCH,
            Benchmark {
                independent: false,
                reverse,
                timed: true,
                workers: 26 * N,
                stock: 2 * N as u32,
                routed: 0,
            },
            |b| f.bind(b, N),
            |seed| f.trial(N, seed),
        )?;
        for (n, width, tpc_first) in [
            (2, 1, false),
            (FORKS, 1, false),
            (FORKS, 1, true),
            (FORKS, WIDTH, false),
            (FORKS, WIDTH, true),
        ] {
            let case = Case {
                n,
                width,
                gated: true,
                tpc_first,
            };
            println!("FORK {case:?}");
            compare_rows(
                s,
                f.rows,
                PITCH,
                Benchmark {
                    independent: true,
                    reverse,
                    timed: n == FORKS,
                    workers: 26 * n,
                    stock: n as u32,
                    routed: 0,
                },
                |b| case.bind(f, b),
                |seed| case.trial(seed),
            )?;
        }
        Ok(())
    })
}
