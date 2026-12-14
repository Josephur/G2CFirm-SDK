// SPDX-License-Identifier: MIT OR Apache-2.0
//! Adversarial bank ordering and missing-publication controls, outside the timers.
use super::*;
use g2cf_mme_desc::PairedReduction;

pub(super) fn bank_order(
    s: &mut DagSession,
    d: &Data,
    code: StagedKernel,
    kernel: &Authenticated<'_>,
    poison: &[u8],
    weights: &[Vec<u8>; 2],
) -> Result<()> {
    // One consumed bank and a trailing copy with no consumer. The latter
    // must never stand in for the Compact static signal.
    let trailing = s.prepare_edma_pipeline(|b| {
        let mut staged = d.graphs(b, code, kernel, 2)?;
        let direct = d
            .graphs(b, code, kernel, 3)?
            .pop()
            .ok_or("missing product")?;
        staged.remove(4);
        staged.insert(3, direct);
        for n in &mut staged {
            n.after.clear();
        }
        b.with_data_dependencies(staged)
    })?;
    let compact = d.mode != Mode::Stock;
    let mme = if compact { 2 } else { 0 };
    let cg = 1 + u32::from(compact);
    let wd = if compact { (2, 0, 0) } else { (0, 0, 2) };
    let x = [inputs(0, 43, 0, false), inputs(1, 43, 0, false)];
    let y = inputs(1, 43, 2, false);
    let c1 = inputs(1, 43, if d.mode == Mode::Reports { 0 } else { 2 }, true);
    let banks = if d.mode == Mode::Reports { &x } else { weights };
    for (i, input) in x.iter().enumerate() {
        s.upload(d.x[i], input)?;
        s.upload(d.banks[i], poison)?;
        s.upload(d.c[i], &guarded(C))?;
    }
    s.upload(d.y, &guarded(A))?;
    s.verify_program(&trailing)?;
    if trailing.counters() != [mme, 0]
        || trailing.increments() != cg
        || trailing.edma_counters() != [5, 5]
    {
        return Err("missing terminal publication on trailing-copy graph".into());
    }
    let r = s.run(&trailing)?;
    if r.sobs != [mme, 0, 5, 5, 0, 0, 0, 0]
        || r.compute_increments != cg
        || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != wd
    {
        return Err(format!("trailing-copy receipts {r:?}").into());
    }
    check(s, d.y, &y, "trailing TPC")?;
    for (i, c) in [&x[0], &c1].into_iter().enumerate() {
        check(s, d.c[i], c, "trailing MME")?;
        check(s, d.banks[i], &banks[i], "trailing bank")?;
        s.upload(d.banks[i], poison)?;
    }
    s.verify_program(&trailing)?;
    s.release(trailing)?;
    println!(
        "PASS {:?} trailing independent copy cg={cg} sobs={:?} exact guards",
        d.mode, r.sobs
    );

    // Reverse eDMA order without moving the consumers. The first MME
    // needs the second copy. Force each possible dirty subset in turn.
    let plan = s.prepare_banked_prefetch(|b| {
        let mut nodes = d.graphs(b, code, kernel, 2)?;
        let last_copy = nodes.remove(3);
        nodes.insert(0, last_copy);
        for n in &mut nodes {
            n.after.clear();
        }
        b.with_data_dependencies(nodes)
    })?;
    s.verify_prefetched(&plan)?;
    {
        let mut runner = s.prefetch(&plan)?;
        for (turn, mask) in [3u8, 0, 1, 2, 3, 0].into_iter().enumerate() {
            for (i, buf) in d.banks.into_iter().enumerate() {
                if mask & (1 << i) != 0 {
                    runner.upload(buf, poison)?;
                }
                runner.upload(d.c[i], &guarded(C))?;
            }
            runner.upload(d.y, &guarded(A))?;
            let copies = mask.count_ones();
            if runner.pending_copies() != copies as usize {
                return Err("bad bank dirty set".into());
            }
            let before = runner.completions();
            let r = runner.run()?;
            let after = runner.completions();
            let delta: [u64; 3] = std::array::from_fn(|i| after[i] - before[i]);
            let e0 = if compact && copies >= 1 { 5 } else { 0 };
            let e1 = if compact && copies == 2 { 5 } else { 0 };
            if r.sobs != [mme, 0, e0, e1, 0, 0, 0, 0]
                || r.compute_increments != cg
                || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != wd
                || delta != [u64::from(cg), 0, u64::from(compact)]
                || runner.needs_fill()
            {
                return Err(format!("bad turn={turn} mask={mask} {r:?} delta={delta:?}").into());
            }
            if runner.download(d.y)? != y {
                return Err("reversed bank TPC or guards".into());
            }
            for (i, c) in [&x[0], &c1].into_iter().enumerate() {
                if runner.download(d.c[i])? != *c
                    || runner.download(d.banks[i])? != banks[i]
                    || runner.download(d.x[i])? != x[i]
                {
                    return Err(format!("reversed bank {i} turn={turn} output or guards").into());
                }
            }
            println!(
                "PASS {:?} reversed banks turn={turn} mask={mask} copies={copies} cg={delta:?} sobs={:?} exact guards",
                d.mode, r.sobs
            );
        }
    }
    s.verify_prefetched(&plan)?;
    s.release_prefetched(plan)?;
    Ok(())
}

// One reduction spans two WDs. Each half contributes one different
// positive integer per column. Their sum is exactly representable in BF16.
pub(super) fn reduction(s: &mut DagSession, weights: &[Vec<u8>; 2]) -> Result<()> {
    let mut a = guarded(8192);
    for (i, v) in a[PAD..PAD + 8192].chunks_exact_mut(2).enumerate() {
        v.copy_from_slice(&(((i * 13 + 7) % 89 + 1) as f32).to_le_bytes()[2..]);
    }
    let mut b = guarded(2 * B);
    for (i, w) in weights.iter().enumerate() {
        b[PAD + i * B..PAD + (i + 1) * B].copy_from_slice(&w[PAD..PAD + B]);
    }
    let mut expected = guarded(4096);
    for (i, v) in expected[PAD..PAD + 4096].chunks_exact_mut(2).enumerate() {
        let sum = (i * 13 + 7) % 89 + 1 + ((4095 - i) * 13 + 7) % 89 + 1;
        v.copy_from_slice(&(sum as f32).to_le_bytes()[2..]);
    }
    let source = load(s, &a)?;
    let bank = s.alloc_sram(a.len() as u64)?;
    let matrix = load(s, &b)?;
    let out = load(s, &guarded(4096))?;
    s.upload(bank, &guarded(8192))?;
    let bind = |binder: &DagBinder<'_>| {
        let copy = Operation::Edma(EdmaTransfer::linear(
            body(source)?,
            body(bank)?,
            8192,
            Element::Bf16,
        )?);
        let g = Gemm::contiguous(
            1,
            4096,
            2048,
            Input::Bf16,
            body(bank)?.address(),
            body(matrix)?.address(),
            body(out)?.address(),
        )?;
        binder.with_data_dependencies(vec![
            Node {
                op: copy,
                after: vec![],
            },
            Node {
                op: Operation::Reduction(PairedReduction::bf16(g).ok_or("unsupported reduction")?),
                after: vec![],
            },
        ])
    };
    let p = s.prepare_edma_pipeline(bind)?;
    s.verify_program(&p)?;
    let r = s.run(&p)?;
    if r.compute_increments != 1
        || r.sobs != [0; 8]
        || r.mme_passthrough != 2
        || p.edma_workers() != 5
    {
        return Err(format!("paired reduction receipts {r:?}").into());
    }
    s.release(p)?;
    check(s, out, &expected, "two-WD sum")?;
    check(s, source, &a, "reduction source")?;
    check(s, bank, &a, "reduction input")?;
    check(s, matrix, &b, "reduction weights")?;
    println!("PASS stock eDMA paired reduction, two WDs, both contributions, counters and guards");
    Ok(())
}
