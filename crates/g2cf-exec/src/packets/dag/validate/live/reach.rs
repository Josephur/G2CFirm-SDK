// SPDX-License-Identifier: MIT OR Apache-2.0
//! Export the private validator's rows in reverse topological rank order.
use super::{Ancestors, lowest_first};
use std::fmt::Write as _;
use std::io::Write as _;

fn rows(deps: &[Vec<usize>], out: &mut impl std::io::Write) -> usize {
    let n = deps.len();
    let order = lowest_first(n, |i| &deps[i]);
    assert_eq!(order.len(), n);
    let mut rank = vec![0; n];
    let mut ancestors = Ancestors::new(n);
    for (offset, &i) in order.iter().enumerate() {
        rank[i] = n - offset;
        for &p in &deps[i] {
            assert!(!ancestors.mark(i, p));
        }
    }
    let mut edges = String::new();
    let count = deps.iter().map(Vec::len).sum::<usize>();
    for (i, parents) in deps.iter().enumerate() {
        for &p in parents {
            assert!(rank[i] < rank[p]);
            write!(edges, " {} {}", rank[i], rank[p]).unwrap();
        }
    }
    for i in order {
        for &p in &deps[i] {
            ancestors.include(i, p);
        }
        let mut marks: Vec<_> = (0..n)
            .filter(|&p| ancestors.has(i, p))
            .map(|p| rank[p])
            .collect();
        let mut emit = |marks: &[usize], answer: &str| {
            write!(out, "reach {} {count}{edges} {}", rank[i], marks.len()).unwrap();
            for m in marks {
                write!(out, " {m}").unwrap();
            }
            writeln!(out, "\t{answer}").unwrap();
        };
        emit(&marks, "ok");
        // Delete a true ancestor or invent a self-edge in the proposed set.
        if marks.is_empty() {
            marks.push(rank[i]);
        } else {
            marks.remove(i % marks.len());
        }
        emit(&marks, "invalid-certificate");
    }
    n
}

#[test]
#[ignore = "exports Rust ancestry for the offline proof"]
fn writes_the_cases() {
    let file = std::fs::File::create(std::env::var_os("G2CF_CASES").unwrap()).unwrap();
    let mut out = std::io::BufWriter::new(file);
    let mut seed = 0x7817_f125_2202_c89bu64;
    let mut pick = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as usize % n
    };
    let mut count = 0;
    for _ in 0..1024 {
        let n = 3 + pick(12);
        let mut ids: Vec<_> = (0..n).collect();
        for i in 1..n {
            ids.swap(i, pick(i + 1));
        }
        let mut deps = vec![vec![]; n];
        for (i, &id) in ids.iter().enumerate() {
            for &p in &ids[..i] {
                if pick(4) == 0 {
                    deps[id].push(p);
                }
            }
        }
        count += rows(&deps, &mut out);
    }
    // Cross 64-bit row boundaries, including indirect dependencies and
    // the full legal fan-in, without relying on numeric node order.
    for n in [63, 64, 65, 127, 128, 129] {
        let mut deps = vec![vec![]; n];
        deps[0] = (1..n.min(65)).collect();
        for i in 65..n {
            deps[i - 64].push(i);
        }
        count += rows(&deps, &mut out);
    }
    out.flush().unwrap();
    assert_eq!(count, 9_248);
    println!("{count} ancestry rows and {count} corrupted sets");
}
