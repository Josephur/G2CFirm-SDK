// SPDX-License-Identifier: MIT OR Apache-2.0
//! The same four operations via host-paced SCAL. Keep the uninstrumented
//! wall measurement separate from the PSOC-clock queue envelopes.
use super::*;
use crate::{
    kernel::Kernel,
    packets::dag::{EdmaTransfer, Node, Operation},
    runtime::dag::{DagConfig, DagSession, QueueProfile},
    tpc::{Cache, IndexSpace},
};

fn queue_span<const STEPS: usize>(q: &QueueProfile) -> Result<(u64, Vec<u64>)> {
    let mut gaps = Vec::with_capacity(STEPS - 1);
    let mut last = 0;
    for i in 0..STEPS {
        let mut first = u64::MAX;
        let mut end = 0;
        let mut ranks = [0; 3];
        for w in q.workers.iter().filter(|w| w.program == i) {
            let interval = w.interval;
            let n = ranks
                .get_mut(interval.engine as usize)
                .ok_or("unexpected queue group")?;
            *n += 1;
            first = first.min(interval.start.wrapping_sub(q.coverage.origin));
            end = end.max(interval.end.wrapping_sub(q.coverage.origin));
        }
        if ranks != [2, 48, 5] || end <= first || end > q.coverage.span_ticks {
            return Err(format!("unexpected DAG trace at step {i}, ranks {ranks:?}").into());
        }
        if i != 0 {
            gaps.push(first.checked_sub(last).ok_or("overlapping DAG steps")?);
        }
        last = end;
    }
    Ok((q.coverage.span_ticks, gaps))
}

/// Run the V5 qualification graph under the host scheduler. The default
/// control uses the very same Compact MME image. The retained variant
/// uses the separate G2R1/G2P1 image with a warmed profile.
pub fn qualify_dag(h6: Option<&[u8]>, retained: bool) -> Result<()> {
    control::<64>(h6, retained)
}

/// Repeat the host-paced comparison at the same length as `--bench-long`.
pub fn qualify_dag_long(h6: Option<&[u8]>, retained: bool) -> Result<()> {
    control::<256>(h6, retained)
}

fn control<const STEPS: usize>(h6: Option<&[u8]>, retained: bool) -> Result<()> {
    let coeff = h6
        .map(|bytes| tpc::Coefficients::verify(tpc::H6_VERSION, bytes))
        .transpose()?;
    let base = Arena::hbm(0x1001_6000_5000_0000, SHARED_BYTES)?.backing();
    let sc = routed_case(
        ProgramLayout::new(base, h6.is_some())?,
        STEPS as u32,
        true,
        h6.is_some(),
        false,
    )?;
    let cfg = DagConfig {
        hbm_bytes: 64 << 20,
        shared_bytes: if STEPS > 64 { 64 << 20 } else { SHARED_BYTES },
    };
    let mut s = if retained {
        let mut s = DagSession::open_compact_mme_reports(cfg)?;
        s.set_mme_completion_reports(true)?;
        s
    } else {
        DagSession::open_compact_mme(cfg)?
    };
    if let Some(c) = coeff {
        s.install_h6(&c)?;
    }
    let data = s.alloc_hbm(sc.prog.data().bytes())?;
    let row = s.alloc_compact_routes(512)?;
    let token = s.alloc_hbm(384)?;
    let v = routed_spans(data.span(), row.subspan(128, 256)?)?;
    let train = routed_train(v.a, v.b, v.c, v.routes_dst)?;
    let producer = native::Plan {
        kernel: native::Pointwise::U32XorAdd,
        unroll: 1,
    };
    let producer_bytes = producer.emit()?;
    let producer = producer.authenticate(Kernel::binary(&producer_bytes)?)?;
    let affine = native::Plan {
        kernel: native::Pointwise::Bf16AddMul,
        unroll: 8,
    };
    let post_bytes = if h6.is_some() {
        silu().emit()?
    } else {
        affine.emit()?
    };
    let k = Kernel::binary(&post_bytes)?;
    let post = if h6.is_some() {
        silu().authenticate(k)?
    } else {
        affine.authenticate(k)?
    };
    let producer_code = s.stage_kernel(&producer)?;
    let post_code = s.stage_kernel(&post)?;
    let space = |rows, height| IndexSpace {
        base: [0; 5],
        grid: [1, rows, 1, 1, 1],
        box_size: [1, height, 1, 1, 1],
        first_tpc: 0,
    };
    let program = s.prepare(|b| {
        let publish = b.tpc_launch(
            producer_code,
            &producer,
            &[
                Tensor::dense(v.routes_src, &[64, 1])?,
                Tensor::dense(v.routes_dst_row, &[64, 1])?,
            ],
            &[0, 0],
            space(1, 1),
            Cache::Prefetch,
        )?;
        let activate = b.tpc_launch(
            post_code,
            &post,
            &[
                Tensor::dense(v.c, &[128, 128])?,
                Tensor::dense(v.y, &[128, 128])?,
            ],
            if h6.is_some() { &[] } else { &[0x3f80, 0x4000] },
            space(128, 8),
            Cache::Prefetch,
        )?;
        let feedback = EdmaTransfer::linear(
            v.y.subspan(0, 128)?,
            token.subspan(128, 128)?,
            128,
            Element::Bf16,
        )?;
        b.with_data_dependencies(
            [
                Operation::Tpc(publish),
                Operation::CompactMme(train),
                Operation::Tpc(activate),
                Operation::Edma(feedback),
            ]
            .into_iter()
            .map(|op| Node { op, after: vec![] })
            .collect(),
        )
    })?;
    s.verify_program(&program)?;
    if retained {
        s.install_compact_profiles(&[&program])?;
    }
    let mut expected_row = [0xa5; 512];
    expected_row[128..384].copy_from_slice(&sc.expected[4096..4352]);
    let mut expected_token = [0xa5; 384];
    let offset = (v.y.address() - data.span().address()) as usize;
    expected_token[128..256].copy_from_slice(&sc.expected[offset..offset + 128]);
    let mut expected = sc.expected;
    expected[4096..4352].copy_from_slice(&sc.init_data[4096..4352]);
    s.upload(data, &sc.init_data)?;
    let sequence = [&program; STEPS];
    for (traced, count) in [(false, if STEPS > 64 { 7 } else { 19 }), (true, 7)] {
        for sample in 0..count {
            s.upload_range(data, 4096, &sc.init_data[4096..128 * 1024])?;
            s.upload(row, &[0xa5; 512])?;
            s.upload(token, &[0xa5; 384])?;
            let (profile, span, mut gaps) = if traced {
                let q = s.run_sequence_queues(&sequence)?;
                let (span, gaps) = queue_span::<STEPS>(&q)?;
                (q.profile, span, gaps)
            } else {
                (s.run_sequence_profiled(&sequence)?, 0, Vec::new())
            };
            if profile.runs.len() != STEPS
                || profile.runs.iter().any(|r| {
                    let v = &r.report;
                    (v.mme_patched, v.mme_skipped, v.mme_passthrough) != (3, 1, 0)
                })
            {
                return Err("incorrect host-paced Compact counters".into());
            }
            compare(&s.download(data)?, &expected)?;
            compare(&s.download(row)?, &expected_row)?;
            compare(&s.download(token)?, &expected_token)?;
            let dispatch: u128 = profile
                .runs
                .iter()
                .map(|r| r.report.submit_to_drain.as_nanos())
                .sum();
            gaps.sort_unstable();
            let gap_mean = gaps.iter().sum::<u64>() as f64 / gaps.len().max(1) as f64 / 50.;
            let p95 = gaps.get(gaps.len() * 95 / 100).copied().unwrap_or(0) as f64 / 50.;
            println!(
                "PASS DAG retained={retained} traced={traced} h6={} sample={sample} steps={STEPS} span_ticks={span} mhz=50 gap_mean_us={gap_mean:.3} gap_p95_us={p95:.3} dispatch_ns={dispatch} wall_ns={} exact guards",
                h6.is_some(),
                profile.wall.as_nanos()
            );
        }
    }
    s.verify_program(&program)?;
    if retained {
        s.evict_compact_profiles()?;
    }
    s.release(program)?;
    s.close()
}
