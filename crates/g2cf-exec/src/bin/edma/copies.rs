// SPDX-License-Identifier: MIT OR Apache-2.0
use g2cf_exec::{
    packets::dag::{EdmaIssue, EdmaTransfer, Node, Operation},
    runtime::dag::{DagConfig, DagSession, PreparedDag, ResidentBuffer},
    tpc::Element,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const GUARD: usize = 4096;
const LEN: usize = 1024 * 1024 + GUARD * 2;

fn run_checked(s: &mut DagSession, p: PreparedDag, count: u32) -> Result<()> {
    s.verify_program(&p)?;
    let before = s.completions();
    let r = s.run(&p)?;
    let after = s.completions();
    if p.increments() != count
        || p.edma_counter() != 5 * count
        || p.edma_counters() != [5 * count, 0]
        || r.sobs != [0, 0, 5 * count, 0, 0, 0, 0, 0]
        || r.compute_increments != count
        || after != [before[0] + u64::from(count), before[1], before[2]]
    {
        return Err(format!("unexpected copy progress {r:?} {before:?} -> {after:?}").into());
    }
    s.verify_program(&p)?;
    s.release(p)?;
    println!(
        "compute={count} sobs={:?} drain={:?}",
        r.sobs, r.submit_to_drain
    );
    Ok(())
}

fn body(b: ResidentBuffer) -> Result<g2cf_exec::arena::Span> {
    Ok(b.subspan(GUARD as u64, (LEN - 2 * GUARD) as u64)?)
}

fn check_copy(
    issues: &[EdmaIssue],
    dispatch: u32,
    src: ResidentBuffer,
    dst: ResidentBuffer,
    rows: usize,
    width: usize,
    [p, q]: [usize; 2],
) -> Result<()> {
    let expected_count = if rows == 1 {
        (width / 128).min(5)
    } else {
        rows
    };
    if issues.len() != expected_count {
        return Err("wrong number of non-padding eDMA slots".into());
    }
    let mut total = 0;
    for (r, x) in issues.iter().enumerate() {
        let (from, to, bytes) = if rows == 1 {
            let lines = width / 128;
            (total, total, (lines / 5 + usize::from(r < lines % 5)) * 128)
        } else {
            (r * p, r * q, width)
        };
        if x.dispatch != dispatch
            || x.ordinal as usize != r / 5
            || x.rank as usize != r % 5
            || x.src != body(src)?.address() + from as u64
            || x.dst != body(dst)?.address() + to as u64
            || x.bytes as usize != bytes
        {
            return Err("sealed eDMA packet disagrees with the input geometry".into());
        }
        total += bytes;
    }
    if total != rows * width {
        return Err("missing expected eDMA payload".into());
    }
    Ok(())
}

fn check_chain(issues: &[EdmaIssue], [a, b, c]: [ResidentBuffer; 3]) -> Result<()> {
    if issues.len() != 10 {
        return Err("expected two five-rank eDMA dispatches".into());
    }
    let width = LEN - 2 * GUARD;
    check_copy(&issues[..5], 0, a, b, 1, width, [width; 2])?;
    check_copy(&issues[5..], 1, b, c, 1, width, [width; 2])
}

fn check(s: &mut DagSession, b: ResidentBuffer, expected: &[u8]) -> Result<()> {
    let actual = s.download(b)?;
    if actual.len() != expected.len() {
        return Err("truncated transfer".into());
    }
    if let Some(i) = actual.iter().zip(expected).position(|(a, b)| a != b) {
        return Err(format!(
            "copy or guard mismatch {:?} byte {i} got {} expected {}",
            b.memory(),
            actual[i],
            expected[i]
        )
        .into());
    }
    Ok(())
}

pub(super) fn run(smoke: bool, selective: bool) -> Result<()> {
    let mut s = DagSession::open(DagConfig::default())?;
    s.set_selective_clear(selective)?;
    let free = s.free_command_pages();
    let a = s.alloc_hbm(LEN as u64)?;
    let b = s.alloc_sram(LEN as u64)?;
    let c = s.alloc_hbm(LEN as u64)?;
    let d = s.alloc_sram(LEN as u64)?;
    let poison = vec![0xd3; LEN];
    // Nonidentical cache lines catch address and rank permutations.
    let mut input = vec![0x97; LEN];
    for (i, word) in input[GUARD..LEN - GUARD].chunks_exact_mut(4).enumerate() {
        word.copy_from_slice(&(i as u32).wrapping_mul(0x9e37_79b1).to_le_bytes());
    }
    for (src, dst) in [(a, b), (b, c), (a, c), (b, d)] {
        s.upload(src, &input)?;
        for (rows, width, p, q) in [
            (1usize, 1280, 1280, 1280),
            (1, 128, 128, 128),
            (1, 1024 * 1024, 1024 * 1024, 1024 * 1024),
            (3, 128, 256, 384),
            (17, 384, 640, 512),
            (1280, 256, 512, 384),
        ] {
            s.upload(dst, &poison)?;
            let mut expected = poison.clone();
            for i in 0..rows {
                let from = GUARD + i * p;
                let to = GUARD + i * q;
                expected[to..to + width].copy_from_slice(&input[from..from + width]);
            }
            let t = if rows == 1 {
                EdmaTransfer::linear(body(src)?, body(dst)?, width as u32, Element::U8)?
            } else {
                EdmaTransfer::pitched(
                    body(src)?,
                    body(dst)?,
                    rows as u32,
                    width as u32,
                    [p as u32, q as u32],
                    Element::U8,
                )?
            };
            let program = s.prepare(|_| {
                Ok(vec![Node {
                    op: Operation::Edma(t),
                    after: vec![],
                }])
            })?;
            // The sealed lists are independent of any returned timestamps.
            // All five ranks retire, even on a one-line transfer.
            let issues = program.edma_issues()?;
            check_copy(&issues, 0, src, dst, rows, width, [p, q])?;
            let expected_count = issues.len();
            println!(
                "copy {:?}->{:?} rows={rows} width={width} pitches={p}/{q} issued_packets={expected_count}",
                src.memory(),
                dst.memory()
            );
            run_checked(&mut s, program, 1)?;
            check(&mut s, src, &input)?;
            check(&mut s, dst, &expected)?;
            if smoke {
                break;
            }
        }
        if smoke {
            break;
        }
    }
    if !smoke {
        s.upload(a, &input)?;
        s.upload(b, &poison)?;
        s.upload(c, &poison)?;
        let mut expected = poison.clone();
        expected[GUARD..LEN - GUARD].copy_from_slice(&input[GUARD..LEN - GUARD]);
        let program = s.prepare(|bind| {
            let mut nodes = Vec::new();
            for (src, dst) in [(a, b), (b, c)] {
                nodes.push(Node {
                    op: Operation::Edma(EdmaTransfer::linear(
                        body(src)?,
                        body(dst)?,
                        (LEN - 2 * GUARD) as u32,
                        Element::U8,
                    )?),
                    after: vec![],
                });
            }
            bind.with_data_dependencies(nodes)
        })?;
        check_chain(&program.edma_issues()?, [a, b, c])?;
        println!("copy HBM->SRAM->HBM with inferred dependencies");
        run_checked(&mut s, program, 2)?;
        for buf in [b, c] {
            check(&mut s, buf, &expected)?;
        }
        check(&mut s, a, &input)?;
    }
    if free != s.free_command_pages() {
        return Err("copy command pages leaked".into());
    }
    s.close()?;
    println!("PASS exact copies, source, padding, guards, CG, SOB and command integrity");
    Ok(())
}

/// Two banks each use their own CP4 monitor rows for the dependent copy.
/// Exercise early closure return, a busy source and cross-bank WAR/WAW.
pub(super) fn flights(selective: bool) -> Result<()> {
    use g2cf_exec::runtime::dag::FlightBank;
    let mut s = DagSession::open(DagConfig::default())?;
    s.set_selective_clear(selective)?;
    let free = s.free_command_pages();
    let mut plans = Vec::new();
    let poison = vec![0x81; LEN];
    let n = (LEN - 2 * GUARD) as u32;
    for bank in [FlightBank::A, FlightBank::B] {
        let a = s.alloc_hbm(LEN as u64)?;
        let b = s.alloc_sram(LEN as u64)?;
        let c = s.alloc_hbm(LEN as u64)?;
        let p = s.prepare_flight_independent(bank, |bind| {
            let mut nodes = Vec::new();
            for (src, dst) in [(a, b), (b, c)] {
                let t = EdmaTransfer::linear(body(src)?, body(dst)?, n, Element::U8)?;
                nodes.push(Node {
                    op: Operation::Edma(t),
                    after: vec![],
                });
            }
            bind.with_data_dependencies(nodes)
        })?;
        check_chain(&p.edma_issues()?, [a, b, c])?;
        if p.edma_counter() != 10 || p.edma_counters() != [10, 0] || p.increments() != 2 {
            return Err("unexpected flight plan".into());
        }
        s.verify_flight(&p)?;
        plans.push((a, b, c, p));
    }
    let conflict = s.prepare_flight(FlightBank::B, |_| {
        let t = EdmaTransfer::linear(body(plans[1].0)?, body(plans[0].0)?, n, Element::U8)?;
        Ok(vec![Node {
            op: Operation::Edma(t),
            after: vec![],
        }])
    })?;
    check_copy(
        &conflict.edma_issues()?,
        0,
        plans[1].0,
        plans[0].0,
        1,
        n as usize,
        [n as usize; 2],
    )?;
    // Test scope cleanup even when a user error discards the ticket.
    s.upload(plans[0].0, &poison)?;
    let before = s.completions();
    let abandoned: Result<()> = s.with_flights(|q| {
        q.submit_inflight(&plans[0].3)?;
        Err("early closure return".into())
    });
    if abandoned.unwrap_err().to_string() != "early closure return"
        || s.completions()[0] != before[0] + 2
    {
        return Err("early return failed to settle accepted work".into());
    }
    for step in 0..32 {
        let mut inputs = [poison.clone(), poison.clone()];
        for (i, row) in inputs.iter_mut().enumerate() {
            for (j, w) in row[GUARD..LEN - GUARD].chunks_exact_mut(4).enumerate() {
                w.copy_from_slice(
                    &((j as u32).wrapping_mul(0x9e37_79b1) ^ (step * 2 + i as u32)).to_le_bytes(),
                );
            }
        }
        let before = s.completions();
        s.with_flights(|q| {
            let mut tickets = Vec::new();
            for (i, (a, b, c, p)) in plans.iter().enumerate() {
                q.upload_range(*a, 0, &inputs[i])?;
                q.upload_range(*b, 0, &poison)?;
                q.upload_range(*c, 0, &poison)?;
                tickets.push(q.submit_inflight(p)?);
                if i == 0
                    && (q.submit_inflight(&conflict).is_ok()
                        || q.download_range(*c, GUARD as u64, 128).is_ok())
                {
                    return Err("accepted a flight access conflict".into());
                }
            }
            for (i, ticket) in tickets.into_iter().enumerate() {
                let r = q.wait_flight(ticket)?;
                if r.edma_counter != 10
                    || r.edma_counters != [10, 0]
                    || r.counters != [0; 2]
                    || r.bank != plans[i].3.bank()
                    || r.mme_totals.is_some()
                {
                    return Err("flight counters or bank mismatch".into());
                }
                for buf in [plans[i].0, plans[i].1, plans[i].2] {
                    if q.download_range(buf, 0, LEN as u64)? != inputs[i] {
                        return Err("data or guard mismatch".into());
                    }
                }
            }
            Ok(())
        })?;
        let reads = 6 * (LEN as u64).div_ceil(DagSession::READ_PIECE_BYTES);
        let uploads = 6 * (LEN as u64).div_ceil(DagSession::UPLOAD_PIECE_BYTES);
        if s.completions() != [before[0] + 4, before[1] + uploads, before[2] + reads] {
            return Err("flight CG mismatch".into());
        }
    }
    for (_, _, _, p) in plans {
        s.verify_flight(&p)?;
        s.release_flight(p)?;
    }
    s.release_flight(conflict)?;
    if free != s.free_command_pages() {
        return Err("flight command pages leaked".into());
    }
    s.close()?;
    println!(
        "PASS 64 two-copy flights, both private banks, counts, exact bytes, guards and early return"
    );
    Ok(())
}
