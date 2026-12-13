// SPDX-License-Identifier: MIT OR Apache-2.0
//! Standalone numerical regression for a two-activation reduction.
use super::*;
use g2cf_mme_desc::PairedReduction;
use g2cf_proto::crypto::sha256;

pub(in crate::runtime::dag) const ORACLE_K: u32 = 4096;
pub(in crate::runtime::dag) const ORACLE_N: u32 = 2048;
const K: u32 = ORACLE_K;
const N: u32 = ORACLE_N;
// Independent stock results for seeds 2..=17, little-endian, in row order.
// Column-tiled BF16, paired BF16, column-tiled FP32, paired FP32.
const DIGESTS: [&str; 4] = [
    "d87126af130e73c9a97fe038bb2972ab78f839e368c01212dc829d855888fd0a",
    "5ce7f61462b2c4e40a13c116fef4ffc486f795d0c14150306dc876c714384648",
    "d8b984472168bbf035387c3803092d60e65b409ec6955fa907e2018ec7aab3a5",
    "28983dd3e21f17ef6b4d8e43ee7a9004e3cbee84956a21824b4b0e31f066fa26",
];
pub(in crate::runtime::dag) const ORACLE_PAIRED_BF16_DIGEST: &str = DIGESTS[1];
pub(in crate::runtime::dag) const ORACLE_PAIRED_FP32_DIGEST: &str = DIGESTS[3];

fn word(seed: u32, i: u32) -> [u8; 2] {
    let mut x = i.wrapping_add(1).wrapping_add(seed);
    for (shift, factor) in [(16, 0x7feb352d), (15, 0x846ca68b)] {
        x = (x ^ (x >> shift)).wrapping_mul(factor);
    }
    x ^= x >> 16;
    (((x & 0x807f) | ((119 + ((x >> 16) & 7)) << 7)) as u16).to_le_bytes()
}

pub(in crate::runtime::dag) fn oracle_digest(bytes: &[u8], want: &str) -> Result<()> {
    let got = sha256(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    if got != want {
        return Err(format!("reduction digest {got}, expected {want}").into());
    }
    Ok(())
}

pub(in crate::runtime::dag) fn oracle_inputs() -> Result<(Vec<u8>, Vec<u8>)> {
    let a_bytes: Vec<_> = (2..=17)
        .flat_map(|seed| (0..K).flat_map(move |i| word(seed, i)))
        .collect();
    let b_bytes: Vec<_> = (0..K * N)
        .flat_map(|i| word(10009, (i % N) * K + i / N))
        .collect();
    oracle_digest(
        &a_bytes[16384..24576],
        "cdb3a2ba2a3c2e74a46dbb29e4fef0324dae754ae13ef7118edc6f604c8ca2fb",
    )?;
    oracle_digest(
        &b_bytes,
        "8f05d6124efa17710ef2539b5afb025249fc0e3e1fcf84e0c80d1c8a6038cb0d",
    )?;
    Ok((a_bytes, b_bytes))
}

fn interior(buf: ResidentBuffer) -> Result<Span> {
    Ok(buf.subspan(GUARD as u64, buf.bytes() - 2 * GUARD as u64)?)
}

pub(in crate::runtime::dag) fn product(
    m: u32,
    a: Span,
    b: Span,
    c: Span,
    arm: usize,
) -> Result<Operation> {
    let av = Bf16Matrix::new(a.address(), a.bytes(), K);
    let bv = Bf16Matrix::new(b.address(), b.bytes(), N);
    if arm < 2 {
        let g = Gemm::bf16(m, K, N, av, bv, Bf16Matrix::new(c.address(), c.bytes(), N))?;
        if arm == 0 {
            return Ok(Operation::Gemm(g));
        }
        Ok(Operation::Reduction(
            PairedReduction::bf16(g).ok_or("BF16 pair")?,
        ))
    } else {
        let g = Fp32Gemm::new(
            m,
            K,
            N,
            BLayout::Kn,
            av,
            bv,
            Fp32Matrix::new(c.address(), c.bytes(), N),
        )?;
        if arm == 2 {
            return Ok(Operation::Fp32(g));
        }
        Ok(Operation::Reduction(
            PairedReduction::fp32(g).ok_or("FP32 pair")?,
        ))
    }
}

fn guarded(body: &[u8]) -> Vec<u8> {
    let mut data = vec![POISON; body.len() + 2 * GUARD];
    data[GUARD..GUARD + body.len()].copy_from_slice(body);
    data
}

/// Run a stock-image control or supply an authenticated U32_ROUTE image
/// under the Compact override to also test a dependent mixed graph.
pub fn reduction_sweep(route: Option<&Path>) -> Result<()> {
    let raw = route.map(fs::read).transpose()?;
    let auth = raw.as_deref().map(load_route_kernel).transpose()?;
    let (a_bytes, b_bytes) = oracle_inputs()?;
    let config = DagConfig::default();
    let mut s = if auth.is_some() {
        DagSession::open_compact_mme(config)?
    } else {
        DagSession::open(config)?
    };

    let b = s.alloc_hbm((b_bytes.len() + 2 * GUARD) as u64)?;
    s.upload(b, &guarded(&b_bytes))?;
    let a = s.alloc_sram(8192 + 2 * GUARD as u64)?;
    let c = [
        s.alloc_sram(4096 + 2 * GUARD as u64)?,
        s.alloc_sram(8192 + 2 * GUARD as u64)?,
    ];
    let mut plans = Vec::new();
    for arm in 0..4 {
        plans.push(s.prepare_grouped(|_| {
            Ok(vec![Node {
                op: product(1, interior(a)?, interior(b)?, interior(c[arm / 2])?, arm)?,
                after: vec![],
            }])
        })?);
    }
    let mut results: [Vec<u8>; 4] = Default::default();
    let mut times: [Vec<Duration>; 4] = Default::default();
    for (row, input) in a_bytes.chunks_exact(8192).enumerate() {
        s.upload(a, &guarded(input))?;
        for i in 0..4 {
            let arm = if row % 2 == 0 { i } else { 3 - i };
            let dst = c[arm / 2];
            s.upload(dst, &vec![POISON; dst.bytes() as usize])?;
            let plan = &plans[arm];
            let before = s.completions();
            let r = s.run(plan)?;
            let credits = if arm % 2 == 0 { 2 } else { 1 };
            if r.compute_increments != credits
                || s.completions() != [before[0] + u64::from(credits), before[1], before[2]]
            {
                return Err("unexpected standalone completion delta".into());
            }
            times[arm].push(r.submit_to_drain);
            results[arm].extend_from_slice(guarded_body(&s.download(dst)?, "reduction")?);
        }
        check_guarded(&s.download(a)?, input, "A")?;
    }
    for (i, p) in plans.into_iter().enumerate() {
        oracle_digest(&results[i], DIGESTS[i])?;
        s.verify_program(&p)?;
        s.release(p)?;
    }
    let us = times.map(|mut t| percentiles(&mut t).0);
    println!(
        "PASS reduction 16 rows, all stock digests, drain p50 us [BF16 split, paired, FP32 split, paired]={us:.3?}"
    );

    // Every admitted height must agree with the independent single-row calls.
    let block = s.alloc_sram((a_bytes.len() + 2 * GUARD) as u64)?;
    s.upload(block, &guarded(&a_bytes))?;
    for m in 2..=16 {
        for arm in [1, 3] {
            let want = &results[arm][..results[arm].len() * m / 16];
            let dst = s.alloc_sram((want.len() + 2 * GUARD) as u64)?;
            s.upload(dst, &vec![POISON; dst.bytes() as usize])?;
            let p = s.prepare(|_| {
                Ok(vec![Node {
                    op: product(
                        m as u32,
                        interior(block)?,
                        interior(b)?,
                        interior(dst)?,
                        arm,
                    )?,
                    after: vec![],
                }])
            })?;
            s.run(&p)?;
            check_guarded(&s.download(dst)?, want, "multirow reduction")?;
            s.verify_program(&p)?;
            s.release(p)?;
        }
    }
    println!("PASS paired BF16 and FP32 stores at every height 1..=16");
    check_guarded(&s.download(block)?, &a_bytes, "block A")?;
    if let Some(auth) = auth {
        mixed(
            &mut s,
            &auth,
            [a, b, c[0], c[1]],
            &a_bytes,
            [&results[1], &results[3]],
        )?;
        s.restore_mme_passthrough()?;
    }
    check_guarded(&s.download(b)?, &b_bytes, "B")?;
    if s.free_command_pages() != s.total_command_pages() {
        return Err("command pages leaked".into());
    }
    s.close()
}

fn mixed(
    s: &mut DagSession,
    auth: &Authenticated<'_>,
    [a, b, c, fp]: [ResidentBuffer; 4],
    inputs: &[u8],
    [expected, fp_expected]: [&[u8]; 2],
) -> Result<()> {
    let code = s.stage_kernel(auth)?;
    let src = s.alloc_hbm(256)?;
    let routes = s.alloc_compact_routes(1024)?;
    s.upload(routes, &[0; 1024])?;
    let target = routes.subspan(512, 256)?;
    let bank = s.alloc_hbm(8 << 20)?;
    // Two projection matrices select opposite halves of the reduction.
    let mut weights = vec![0; 8 << 20];
    for i in 0..2048 {
        let off = (i / 1024) * (4 << 20) + 2 * (i * 1024 + i % 1024);
        weights[off..off + 2].copy_from_slice(&0x3f80u16.to_le_bytes());
    }
    s.upload(bank, &weights)?;
    let dst = s.alloc_sram(2048 + 2 * GUARD as u64)?;
    let prepare = |s: &mut DagSession, extra: &[ResidentBuffer]| {
        s.prepare(|binder| {
            let route = binder.tpc_launch(
                code,
                auth,
                &[
                    Tensor::dense(src.span(), &[64, 1])?,
                    Tensor::dense(target, &[64, 1])?,
                ],
                &[0, 1],
                IndexSpace {
                    base: [0; 5],
                    grid: [1; 5],
                    box_size: [1; 5],
                    first_tpc: 0,
                },
                Cache::Prefetch,
            )?;
            let projection = binder.compact_train(
                2048,
                1024,
                1,
                1,
                &[(1, Input::Bf16)],
                interior(c)?,
                bank.span(),
                2,
                4 << 20,
                interior(dst)?,
                target.subspan(0, 4)?,
            )?;
            let mut nodes = Vec::new();
            for &buf in extra {
                nodes.push(Node {
                    op: product(1, interior(a)?, interior(b)?, interior(buf)?, 1)?,
                    after: vec![],
                });
            }
            let base = nodes.len();
            nodes.extend([
                Node {
                    op: product(1, interior(a)?, interior(b)?, interior(fp)?, 3)?,
                    after: vec![],
                },
                Node {
                    op: product(1, interior(a)?, interior(b)?, interior(c)?, 1)?,
                    after: vec![base],
                },
                Node {
                    op: Operation::Tpc(route),
                    after: vec![base + 1],
                },
                Node {
                    op: Operation::CompactMme(projection),
                    after: vec![base + 1, base + 2],
                },
            ]);
            Ok(nodes)
        })
    };
    let p = prepare(s, &[])?;
    // Stay below the 128-increment limit with per-node signaling. Each
    // additional paired product consumes two WDs and two increments.
    let extra = (0..58)
        .map(|_| s.alloc_sram(c.bytes()))
        .collect::<Result<Vec<_>>>()?;
    let mut prep = Vec::new();
    let mut drain = Vec::new();
    let mut verify = Vec::new();
    let mut transfers = None;
    for (i, (row, want)) in inputs
        .chunks_exact(8192)
        .zip(expected.chunks_exact(4096))
        .enumerate()
    {
        let id = i % 2;
        let mut words = [0; 256];
        words[..4].copy_from_slice(&(0x10000u32 + id as u32).to_le_bytes());
        s.upload(src, &words)?;
        s.upload(a, &guarded(row))?;
        let start = Instant::now();
        let counts = s.completions();
        let large = prepare(s, &extra)?;
        prep.push(start.elapsed());
        let after = s.completions();
        let delta = std::array::from_fn::<_, 3, _>(|j| after[j] - counts[j]);
        if transfers.replace(delta).is_some_and(|prev| prev != delta) || large.increments() != 124 {
            return Err("inconsistent long-prefix preparation".into());
        }
        for (program, prefix) in [(&p, &[][..]), (&large, extra.as_slice())] {
            for out in [fp, c, dst].into_iter().chain(prefix.iter().copied()) {
                s.upload(out, &vec![POISON; out.bytes() as usize])?;
            }
            let before = s.completions();
            let r = s.run(program)?;
            if !(program.increments()..=program.increments() + 1).contains(&r.compute_increments)
                || s.completions()
                    != [
                        before[0] + u64::from(r.compute_increments),
                        before[1],
                        before[2],
                    ]
            {
                return Err("mixed reduction credit mismatch".into());
            }
            if (r.mme_passthrough, r.mme_patched, r.mme_skipped)
                != (4 + 2 * prefix.len() as u32, 1, 0)
            {
                return Err("mixed cursor mismatch".into());
            }
            let mut published = [0; 1024];
            published[512..768].copy_from_slice(&words);
            if s.download(routes)? != published {
                return Err("mixed publication mismatch".into());
            }
            check_guarded(&s.download(a)?, row, "mixed input")?;
            check_guarded(
                &s.download(fp)?,
                &fp_expected[i * 8192..][..8192],
                "mixed FP32",
            )?;
            check_guarded(&s.download(c)?, want, "mixed reduction")?;
            check_guarded(
                &s.download(dst)?,
                &want[id * 2048..][..2048],
                "projected half",
            )?;
            if !prefix.is_empty() {
                drain.push(r.submit_to_drain);
            }
            for &out in prefix {
                check_guarded(&s.download(out)?, want, "stock prefix")?;
            }
        }
        let start = Instant::now();
        s.verify_program(&large)?;
        verify.push(start.elapsed());
        s.release(large)?;
    }
    println!(
        "PASS 60 stock products + TPC + Compact x16, 120 bypass WDs, 124 graph increments, prepare CG {:?}, p50 us prepare {:.3} drain {:.3} verify {:.3}",
        transfers.unwrap(),
        percentiles(&mut prep).0,
        percentiles(&mut drain).0,
        percentiles(&mut verify).0
    );
    s.verify_program(&p)?;
    if s.download(bank)? != weights {
        return Err("projection bank changed".into());
    }
    println!(
        "PASS reduction -> TPC + Compact x16, 4 bypass WDs and 1 patched, {} graph credits",
        p.increments()
    );
    s.release(p)
}
