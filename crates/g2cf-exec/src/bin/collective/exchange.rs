// SPDX-License-Identifier: MIT OR Apache-2.0
//! Single-device byte exchange qualification. Derive expected buffers
//! directly from participant order, independently of the HBM layout.
use g2cf_exec::collective::LocalExchange;
use std::error::Error;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Case {
    name: &'static str,
    plan: LocalExchange,
    input: Vec<Vec<u8>>,
    expected: Vec<Vec<u8>>,
}

fn message(id: usize, n: usize) -> Vec<u8> {
    (0..n)
        .map(|i| {
            let word = (i as u32).wrapping_mul(0x45d9f3b) ^ (id as u32).wrapping_mul(0x9e3779b1);
            (word ^ (word >> 11) ^ (word >> 24)) as u8
        })
        .collect()
}

fn broadcast(n: usize, bytes: usize) -> Result<Case> {
    let data = message(n, bytes);
    Ok(Case {
        name: "broadcast",
        plan: LocalExchange::broadcast(n, bytes)?,
        expected: vec![data.clone(); n],
        input: vec![data],
    })
}

fn cases() -> Result<Vec<Case>> {
    let mut cases = vec![broadcast(3, 385)?];
    let sizes = [17, 0, 1, 127, 128, 129, 383, 384, 385, 4097];
    let pieces: Vec<_> = sizes
        .iter()
        .enumerate()
        .map(|(i, &n)| message(i, n))
        .collect();
    cases.push(Case {
        name: "gather",
        plan: LocalExchange::gather(&sizes)?,
        input: pieces.clone(),
        expected: vec![pieces.concat()],
    });
    cases.push(Case {
        name: "scatter",
        plan: LocalExchange::scatter(&sizes)?,
        input: vec![pieces.concat()],
        expected: pieces.clone(),
    });
    cases.push(Case {
        name: "all-gather",
        plan: LocalExchange::all_gather(&sizes)?,
        expected: vec![pieces.concat(); pieces.len()],
        input: pieces,
    });
    for (n, sparse) in [(3, false), (17, true), (16, false)] {
        let mut sizes = Vec::new();
        let mut input = vec![Vec::new(); n];
        let mut expected = vec![Vec::new(); n];
        for (i, tx) in input.iter_mut().enumerate() {
            for (j, rx) in expected.iter_mut().enumerate() {
                let k = i * n + j;
                let len = if sparse && (i == 0 || j == n - 1 || k % 3 == 1) {
                    0
                } else {
                    1 + k * 67 % 1031
                };
                let m = message(k + 7, len);
                sizes.push(len);
                tx.extend_from_slice(&m);
                rx.extend_from_slice(&m);
            }
        }
        cases.push(Case {
            name: "all-to-all",
            plan: LocalExchange::all_to_all(n, &sizes)?,
            input,
            expected,
        });
    }
    cases.push(broadcast(5, 65537)?);
    // Return to the first shape with a different payload after queue wrap.
    let mut last = broadcast(3, 385)?;
    last.input[0].reverse();
    for v in &mut last.expected {
        v.reverse();
    }
    cases.push(last);
    Ok(cases)
}

fn check(
    set: &[Case],
    mut run: impl FnMut(&LocalExchange, &[&[u8]]) -> Result<Vec<Vec<u8>>>,
) -> Result<()> {
    let mut copies = 0;
    let mut bytes = 0;
    for c in set {
        let input: Vec<_> = c.input.iter().map(Vec::as_slice).collect();
        let output = run(&c.plan, &input)?;
        if output != c.expected {
            return Err(format!("incorrect {} result", c.name).into());
        }
        let count: usize = output.iter().map(Vec::len).sum();
        bytes += count;
        copies += c.plan.copies();
        println!(
            "{} in={} out={} output_bytes={count} arena={} copies={}",
            c.name,
            input.len(),
            output.len(),
            c.plan.arena_bytes(),
            c.plan.copies()
        );
    }
    println!(
        "Local exchanges={} copies={copies} rank_transfers={} exact_bytes={bytes}",
        set.len(),
        3 * copies
    );
    Ok(())
}

pub fn offline() -> Result<()> {
    let mut all = cases()?;
    all.push(broadcast(1, 4_194_048)?);
    check(&all, |plan, input| Ok(plan.model(input)?))?;
    println!("PASS local exchange model, no device opened");
    Ok(())
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn live(profile: g2cf_exec::runtime::collective::Profile, mode: &str) -> Result<()> {
    let set = match mode {
        "--exchange-single" => vec![broadcast(3, 385)?],
        "--exchange-limit" => vec![broadcast(1, 4_194_048)?],
        "--exchange-sweep" => cases()?,
        _ => return Err("unexpected exchange mode".into()),
    };
    let capacity = set
        .iter()
        .map(|c| c.plan.arena_bytes())
        .max()
        .ok_or("no work")?;
    profile.with_exchange(capacity, |q| {
        let remaining = q.remaining_copies();
        let mut bad: Vec<_> = set[0].input.iter().map(Vec::as_slice).collect();
        bad[0] = &bad[0][1..];
        if q.run(&set[0].plan, &bad).is_ok() || q.remaining_copies() != remaining {
            return Err("short input changed the copy budget".into());
        }
        check(&set, |plan, input| {
            let prior = q.remaining_copies();
            let result = q.run(plan, input)?;
            if q.remaining_copies().checked_add(plan.copies()) != Some(prior) {
                return Err("exchange copy count mismatch".into());
            }
            Ok(result)
        })?;
        println!(
            "Short input refused without spending a receipt. Remaining copies={}",
            q.remaining_copies()
        );
        Ok(())
    })
}
