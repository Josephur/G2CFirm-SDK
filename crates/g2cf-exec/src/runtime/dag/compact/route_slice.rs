// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exact partial-store qualification with a reviewed one-point TPC image.
mod grouped;
mod relays;
pub use relays::{
    compact_branch_sweep, compact_fast_sync_sweep, compact_fusion_sweep, compact_independent_sweep,
    compact_planned_sweep, compact_planned_sync_sweep, compact_train_sweep, relay_sweep,
};
mod windows;
use super::*;
use crate::tpc::{Element, KernelSpec, Operand, U32Slice};
pub use grouped::grouped_sweep;
pub use windows::{
    AlternatingConfig, ArenaImage, capacity_sweep, compact_alternating_sweep, compact_arena_check,
    compact_arena_edge_check,
    compact_mixed_links_sweep, compact_mixed_pipeline_sweep, compact_pipeline_sweep,
    compact_profiles_sweep, compact_reused_contexts_sweep, compact_routed_pipeline_sweep,
    compact_setup_sweep, compact_short_sweep, compact_sync_sweep, compact_wide_sweep,
    queue_replay_sweep, queue_sweep, report_sweep, snapshot_sweep, stream_sweep, window_sweep,
};

pub(in crate::runtime) const SLICE: U32Slice = U32Slice {
    output: 1,
    offset_scalar: 0,
    words: 16,
};
const POINT: IndexSpace = IndexSpace {
    base: [0; 5],
    grid: [1; 5],
    box_size: [1; 5],
    first_tpc: 0,
};
pub(in crate::runtime) const SPEC: KernelSpec<'static> = KernelSpec {
    text_sha384: [
        0x39, 0xa, 0x77, 0x60, 0xa1, 0x3e, 0xf5, 0x2b, 0x6e, 0x40, 0xf, 0xf0, 0x40, 0x94, 0xb5,
        0xb4, 0xf3, 0x29, 0x68, 0x8a, 0x1d, 0x90, 0x93, 0xc5, 0xaf, 0x53, 0xbb, 0x27, 0x22, 0xbb,
        0xa2, 0x89, 0xbd, 0x2c, 0xc, 0xba, 0x35, 0xa1, 0xc5, 0x17, 0x43, 0x54, 0xbe, 0xfb, 0x90,
        0xc2, 0x75, 0x4e,
    ],
    operands: &[Operand::Input(Element::U32), Operand::Output(Element::U32)],
    scalar_words: 3,
    validate: |t, s, p| {
        if *p != POINT
            || s[0] >= 32
            || s[1] > 0xffff
            || s[2] > 0xffff
            || t[0] != Tensor::dense(t[0].buffer, &[64])?
            || t[1] != Tensor::dense(t[1].buffer, &[s[0] + 16])?
        {
            return Err(crate::packets::PacketError::Job);
        }
        Ok(())
    },
};

struct Writer<'a> {
    kernel: &'a Authenticated<'a>,
    code: StagedKernel,
    source: ResidentBuffer,
    routes: ResidentBuffer,
}

impl Writer<'_> {
    fn publish(&self, binder: &DagBinder<'_>, target: Span, delta: u32) -> Result<Operation> {
        let (output, offset) = SLICE.descriptor(self.routes.span(), target)?;
        Ok(Operation::Tpc(binder.tpc_launch(
            self.code,
            self.kernel,
            &[Tensor::dense(self.source.span(), &[64])?, output],
            &[offset, delta, 15],
            POINT,
            Cache::Prefetch,
        )?))
    }
}

fn source(step: u32) -> Vec<G2cfMmeCompactSlot> {
    (0..64)
        .map(|i| G2cfMmeCompactSlot {
            expert_id: ((i + step) % 16) as u16,
            m_rows: 1,
        })
        .collect()
}

const BYTES: usize = 2 * GUARD + 512;

/// Verify every word offset against a poisoned HBM window before allowing
/// any firmware consumer to read the device-published route words.
pub fn route_slice_sweep(path: &Path) -> Result<()> {
    let raw = fs::read(path)?;
    let kernel = SPEC.authenticate_u32_slice(Kernel::binary(&raw)?, SLICE)?;
    let mut session = DagSession::open_compact_mme(DagConfig {
        hbm_bytes: 64 << 20,
        shared_bytes: 4 << 20,
    })?;
    let w = Writer {
        kernel: &kernel,
        code: session.stage_kernel(&kernel)?,
        source: session.alloc_hbm(256)?,
        routes: session.alloc_compact_routes(BYTES as u64)?,
    };
    let free = session.free_command_pages();
    check_offsets(&mut session, &w)?;
    mixed(&mut session, &w)?;
    if session.free_command_pages() != free {
        return Err("route command pages leaked".into());
    }
    session.close()
}

fn check_offsets(session: &mut DagSession, w: &Writer<'_>) -> Result<()> {
    for off in 0..32 {
        let mut words = source(off as u32);
        words[3] = Default::default();
        let input = encode_slots(&words);
        session.upload(w.source, &input)?;
        let mut expected = vec![POISON; BYTES];
        session.upload(w.routes, &expected)?;
        let start = GUARD + off * 4;
        let target = w.routes.subspan(start as u64, 64)?;
        let p = session.prepare(|binder| {
            Ok(vec![Node {
                op: w.publish(binder, target, 3)?,
                after: vec![],
            }])
        })?;
        session.run(&p)?;
        expected[start..start + 64].copy_from_slice(&encode_slots(&transform_routes(
            &words[..16],
            3,
            15,
        )));
        let actual = session.download(w.routes)?;
        if let Some(pos) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
            return Err(format!(
                "partial output at offset {off} differs at byte {pos}, got {}, expected {}",
                actual[pos], expected[pos]
            )
            .into());
        }
        if session.download(w.source)? != input {
            return Err("route source changed".into());
        }
        session.verify_program(&p)?;
        session.release(p)?;
    }
    println!("PASS guarded TPC publication at all 32 word offsets");
    Ok(())
}

// Each writer crosses a cache line. Starts are 34 and 39 words apart.
const PREFIX: [usize; 3] = [2, 18, 23];
const SHAPE: ShapeSpec = ShapeSpec {
    label: "route slice",
    k: 512,
    n: 2048,
    input: Input::Bf16,
};
const ROW_BYTES: usize = SHAPE.n as usize * 2;
const PITCH: usize = ROW_BYTES + 2 * GUARD;
const TRAIN_PITCH: usize = 8 * ROW_BYTES + 2 * GUARD;
const BASE: usize = GUARD + 17 * 4;

fn start(i: usize) -> usize {
    BASE + 4 * (PREFIX[..=i].iter().sum::<usize>() + 16 * i)
}

fn mixed(s: &mut DagSession, w: &Writer<'_>) -> Result<()> {
    let ds = build_dataset(SHAPE);
    let bank = s.alloc_hbm(16 * SHAPE.stride() as u64)?;
    ds.upload_bank(s, bank, SHAPE, 16)?;
    let input = ds.build_a(SHAPE, 8, 1);
    let a = s.alloc_sram(input.len() as u64)?;
    s.upload(a, &input)?;
    let count = PREFIX.iter().sum::<usize>();
    let stock = s.alloc_sram((count * PITCH) as u64)?;
    let out = s.alloc_sram((2 * PREFIX.len() * TRAIN_PITCH) as u64)?;
    let mut expected = vec![POISON; BYTES];
    expected[BASE..start(PREFIX.len() - 1) + 64].fill(0);
    s.upload(w.routes, &expected)?;

    let prepare = |s: &mut DagSession, range: std::ops::Range<usize>| {
        s.prepare(|binder| {
            let mut nodes = Vec::new();
            for i in range {
                let first = nodes.len();
                let index: usize = PREFIX[..i].iter().sum();
                for j in index..index + PREFIX[i] {
                    nodes.push(Node {
                        op: Operation::Gemm(Gemm::contiguous(
                            1,
                            SHAPE.k,
                            SHAPE.n,
                            SHAPE.input,
                            a.address(),
                            bank.address(),
                            stock.address() + (j * PITCH + GUARD) as u64,
                        )?),
                        after: vec![],
                    });
                }
                let target = w.routes.subspan(start(i) as u64, 64)?;
                let writer = nodes.len();
                nodes.push(Node {
                    op: w.publish(binder, target, i as u32)?,
                    after: (first..writer).collect(),
                });
                for j in 0..2 {
                    let dst = out.subspan(
                        ((i * 2 + j) * TRAIN_PITCH + GUARD) as u64,
                        (8 * ROW_BYTES) as u64,
                    )?;
                    let train = binder.compact_train(
                        SHAPE.k,
                        SHAPE.n,
                        1,
                        8,
                        &[(8, SHAPE.input)],
                        a.span(),
                        bank.span(),
                        16,
                        SHAPE.stride() as u32,
                        dst,
                        target.subspan(j as u64 * 32, 32)?,
                    )?;
                    nodes.push(Node {
                        op: Operation::CompactMme(train),
                        after: (writer..nodes.len()).collect(),
                    });
                }
            }
            Ok(nodes)
        })
    };
    let separate = (0..PREFIX.len())
        .map(|i| prepare(s, i..i + 1))
        .collect::<Result<Vec<_>>>()?;
    let combined = prepare(s, 0..PREFIX.len())?;
    let stock_ref = ds.expected_c(SHAPE, 1, &[(1, SHAPE.input)], &source(0)[..1]);
    let mut samples = [Vec::new(), Vec::new()];
    let pi = s.compute_pi();
    for step in 0..38 {
        for arm in [0, 1].map(|x| x ^ (step as usize % 2)) {
            // Both timed arms see the same IDs, with a fresh permutation on each launch.
            let words = source(step + arm as u32 * 8);
            let src = encode_slots(&words);
            s.upload(w.source, &src)?;
            for (i, _) in PREFIX.iter().enumerate() {
                let routes = transform_routes(&words[..16], i as u32, 15);
                expected[start(i)..start(i) + 64].copy_from_slice(&encode_slots(&routes));
            }
            let seq: Vec<_> = if arm == 0 {
                separate.iter().collect()
            } else {
                vec![&combined]
            };
            for buf in [stock, out] {
                s.upload(buf, &vec![POISON; buf.bytes() as usize])?;
            }
            let before = s.completions();
            let traced = step >= 36;
            let reports = if traced {
                let profile = s.run_sequence_traced(&seq)?;
                let gaps: u64 = profile
                    .runs
                    .iter()
                    .filter_map(|r| r.device?.gap_ticks)
                    .sum();
                println!(
                    "slice publications={} gap_us={:.3}",
                    seq.len(),
                    gaps as f64 / 50.
                );
                profile.runs.into_iter().map(|r| r.report).collect()
            } else {
                let t = Instant::now();
                let r = s.run_sequence(&seq)?;
                if step >= 4 {
                    samples[arm].push(t.elapsed());
                }
                r
            };
            let mut credits = 0;
            for (i, (r, p)) in reports.iter().zip(&seq).enumerate() {
                let (pass, patch) = if arm == 0 {
                    (PREFIX[i], 16)
                } else {
                    (count, 16 * PREFIX.len())
                };
                if (r.mme_passthrough, r.mme_patched, r.mme_skipped)
                    != (pass as u32, patch as u32, 0)
                    || r.sobs[..2] != p.counters()
                    || !(p.increments()..=p.increments() + 1).contains(&r.compute_increments)
                {
                    return Err(format!("slice counters {r:?}").into());
                }
                credits += u64::from(r.compute_increments);
            }
            let tx = u64::from(traced);
            if reports.len() != seq.len()
                || s.completions() != [before[0] + credits, before[1] + tx, before[2] + 2 * tx]
            {
                return Err("slice completion mismatch".into());
            }
            if s.download(w.routes)? != expected
                || s.download(w.source)? != src
                || s.download(a)? != input
            {
                return Err("slice routes, passthrough zeros, input or guards changed".into());
            }
            for part in s.download(stock)?.chunks_exact(PITCH) {
                check_guarded(part, &stock_ref, "stock prefix")?;
            }
            for (j, part) in s.download(out)?.chunks_exact(TRAIN_PITCH).enumerate() {
                let offset = (j % 2) * 8;
                let routes = transform_routes(&words[offset..offset + 8], (j / 2) as u32, 15);
                let want = ds.expected_c(SHAPE, 1, &[(8, SHAPE.input)], &routes);
                check_guarded(part, &want, "slice train")?;
            }
        }
    }
    let bytes = s.compute_pi().wrapping_sub(pi);
    if u64::from(bytes) < 2 * CCB {
        return Err("slice sweep did not wrap the compute ring twice".into());
    }
    println!("slice compute CCB bytes={bytes}");
    println!(
        "PASS 43 bypass + 48 patched per arm, graph credits {:?} vs {}, host p50 us [separate, combined] {:.3?}",
        separate
            .iter()
            .map(PreparedDag::increments)
            .collect::<Vec<_>>(),
        combined.increments(),
        samples.map(|mut v| percentiles(&mut v).0)
    );
    for p in separate.into_iter().chain([combined]) {
        s.verify_program(&p)?;
        s.release(p)?;
    }
    s.restore_mme_passthrough()?;
    if s.mme_counters()?
        .ok_or("missing MME counters")?
        .iter()
        .any(|c| c.mode != 0 || c.flags != 0 || c.fault_code != 0)
    {
        return Err("slice mode-0 restore failed".into());
    }
    Ok(())
}
