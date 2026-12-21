// SPDX-License-Identifier: MIT OR Apache-2.0
//! Live HL-225 CoreSight common-clock hardware activity verification on a
//! combined MME + TPC + eDMA workload with an uninstrumented wall-time control.
#![forbid(unsafe_code)]

use g2cf_exec::{
    arena::Span,
    kernel::Kernel,
    packets::dag::{EdmaTransfer, Node, Operation},
    runtime::{
        coresight::CoreSightConfig,
        dag::{DagBinder, DagConfig, DagSession, PreparedDag, ResidentBuffer, StagedKernel},
    },
    tpc::{
        Authenticated, BF16_ADD, Cache, Element, IndexSpace, Tensor,
        native::{Plan, Pointwise},
    },
    trace::{Engine, duration},
};
use g2cf_mme_desc::{Gemm, Input};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const K: u32 = 2048;
const M: u32 = 24;
const A: usize = (M * K * 2) as usize;
const B: usize = (K * K * 2) as usize;
const PAD: usize = 4096;
const POISON: u8 = 0xa5;
const ETR_BYTES: u64 = 1 << 20;

fn guarded(n: usize) -> Vec<u8> {
    vec![POISON; n + 2 * PAD]
}

fn weights(rev: bool) -> Vec<u8> {
    let mut v = guarded(B);
    let n = K as usize;
    v[PAD..PAD + B].fill(0);
    for i in 0..n {
        let j = if rev { n - i - 1 } else { i };
        let at = PAD + 2 * (i * n + j);
        v[at..at + 2].copy_from_slice(&0x3f80u16.to_le_bytes());
    }
    v
}

fn data(seed: usize, add: usize, rev: bool) -> Vec<u8> {
    let mut v = guarded(A);
    let n = K as usize;
    for (i, b) in v[PAD..PAD + A].chunks_exact_mut(2).enumerate() {
        let j = if rev { n - 1 - i % n } else { i % n };
        let x = ((i / n * 23 + j * 37 + seed * 17) % 113 + 1 + add) as f32;
        b.copy_from_slice(&x.to_le_bytes()[2..]);
    }
    v
}

fn body(buf: ResidentBuffer) -> Result<Span> {
    Ok(buf.subspan(PAD as u64, buf.bytes() - (2 * PAD) as u64)?)
}

fn gemm(x: Span, w: Span, y: Span) -> Result<Node> {
    Ok(Node {
        op: Operation::Gemm(Gemm::contiguous(
            M,
            K,
            K,
            Input::Bf16,
            x.address(),
            w.address(),
            y.address(),
        )?),
        after: vec![],
    })
}

fn copy(src: Span, dst: Span) -> Result<Node> {
    Ok(Node {
        op: Operation::Edma(EdmaTransfer::linear(
            src,
            dst,
            u32::try_from(src.bytes())?,
            Element::Bf16,
        )?),
        after: vec![],
    })
}

#[allow(clippy::too_many_arguments)]
fn prepare_independent(
    s: &mut DagSession,
    input: ResidentBuffer,
    out_mme: ResidentBuffer,
    out_tpc: ResidentBuffer,
    w0: ResidentBuffer,
    w1: ResidentBuffer,
    sram_bank: ResidentBuffer,
    code: StagedKernel,
    k: &Authenticated<'_>,
) -> Result<PreparedDag> {
    let x = body(input)?;
    let y_mme = body(out_mme)?;
    let y_tpc = body(out_tpc)?;
    let w0_s = body(w0)?;
    let w1_s = body(w1)?;
    let bank_s = body(sram_bank)?;
    let rows = M * K / 128;
    s.prepare(|b: &DagBinder<'_>| -> Result<Vec<Node>> {
        let tpc = b.tpc_launch(
            code,
            k,
            &[
                Tensor::dense(x, &[128, rows])?,
                Tensor::dense(y_tpc, &[128, rows])?,
            ],
            &[0x4000],
            IndexSpace {
                base: [0; 5],
                grid: [1, rows, 1, 1, 1],
                box_size: [1, rows / 24, 1, 1, 1],
                first_tpc: 0,
            },
            Cache::Prefetch,
        )?;
        b.with_data_dependencies(vec![
            gemm(x, w1_s, y_mme)?,
            Node {
                op: Operation::Tpc(tpc),
                after: vec![],
            },
            copy(w0_s, bank_s)?,
        ])
    })
}

fn prepare_serial(
    s: &mut DagSession,
    input: ResidentBuffer,
    outs: &[ResidentBuffer; 5],
    w0: ResidentBuffer,
    w1: ResidentBuffer,
    code: StagedKernel,
    k: &Authenticated<'_>,
) -> Result<PreparedDag> {
    let x = body(input)?;
    let y0 = body(outs[0])?;
    let y1 = body(outs[1])?;
    let y2 = body(outs[2])?;
    let y3 = body(outs[3])?;
    let y4 = body(outs[4])?;
    let w0_s = body(w0)?;
    let w1_s = body(w1)?;
    let rows = M * K / 128;
    s.prepare(|b: &DagBinder<'_>| -> Result<Vec<Node>> {
        let tpc = b.tpc_launch(
            code,
            k,
            &[
                Tensor::dense(y0, &[128, rows])?,
                Tensor::dense(y1, &[128, rows])?,
            ],
            &[0x4000],
            IndexSpace {
                base: [0; 5],
                grid: [1, rows, 1, 1, 1],
                box_size: [1, rows / 24, 1, 1, 1],
                first_tpc: 0,
            },
            Cache::Prefetch,
        )?;
        b.with_data_dependencies(vec![
            gemm(x, w0_s, y0)?,
            Node {
                op: Operation::Tpc(tpc),
                after: vec![],
            },
            gemm(y1, w1_s, y2)?,
            copy(y2, y3)?,
            gemm(y3, w1_s, y4)?,
        ])
    })
}

fn ticks_to_us(ticks: u64, hz: u64) -> f64 {
    duration(ticks, hz)
        .map(|d| d.as_secs_f64() * 1e6)
        .unwrap_or(0.0)
}

fn print_report(
    label: &str,
    plain_us: f64,
    cs_inner_us: f64,
    cs_outer_us: f64,
    run: &g2cf_exec::runtime::dag::CoreSightRun,
) {
    let r = &run.report;
    let hz = r.measured_hz;
    let span = r.coverage.span_ticks;
    let mme = r.union_ticks(Engine::Mme);
    let tpc = r.union_ticks(Engine::Tpc);
    let edma = r.union_ticks(Engine::Edma);
    let ov_mt = r.overlap_ticks(&[Engine::Mme, Engine::Tpc]);
    let ov_me = r.overlap_ticks(&[Engine::Mme, Engine::Edma]);
    let ov_te = r.overlap_ticks(&[Engine::Tpc, Engine::Edma]);
    let ov_3 = r.overlap_ticks(&[Engine::Mme, Engine::Tpc, Engine::Edma]);
    let idle = r.idle_ticks();
    println!(
        "CORESIGHT {label}: etr_bytes={} psoc_hz={hz} plain_wall_us={plain_us:.3} cs_inner_wall_us={cs_inner_us:.3} cs_outer_us={cs_outer_us:.3} inner_delta_us={:+.3}",
        run.capture.written_bytes,
        cs_inner_us - plain_us
    );
    println!(
        "  span={span} ({:.3} us) MME={mme} ({:.3} us) TPC={tpc} ({:.3} us) eDMA={edma} ({:.3} us)",
        ticks_to_us(span, hz),
        ticks_to_us(mme, hz),
        ticks_to_us(tpc, hz),
        ticks_to_us(edma, hz),
    );
    println!(
        "  overlap: MME&TPC={ov_mt} ({:.2}%) MME&eDMA={ov_me} ({:.2}%) TPC&eDMA={ov_te} ({:.2}%) 3-way={ov_3} ({:.2}%)",
        r.overlap_percent(&[Engine::Mme, Engine::Tpc]),
        r.overlap_percent(&[Engine::Mme, Engine::Edma]),
        r.overlap_percent(&[Engine::Tpc, Engine::Edma]),
        r.overlap_percent(&[Engine::Mme, Engine::Tpc, Engine::Edma]),
    );
    println!(
        "  idle: ticks={idle} ({:.3} us, {:.2}%) gaps={}",
        ticks_to_us(idle, hz),
        r.idle_percent(),
        r.idle_gaps().len(),
    );
    for src in &r.sources {
        println!(
            "  src id={} stm={} engine={:?} wire_bytes={} events={} pairs={} freq={:?}",
            src.trace_id,
            src.stm_index,
            src.engine,
            src.wire_bytes,
            src.events,
            src.pairs,
            src.freq_hz
        );
    }
}

pub(super) fn run(path: Option<&str>) -> Result<()> {
    let native_plan = Plan {
        kernel: Pointwise::Bf16Add,
        unroll: 1,
    };
    let text = match path {
        Some(p) => std::fs::read(p)?,
        None => native_plan.emit()?,
    };
    let k = match path {
        Some(_) => BF16_ADD.authenticate(Kernel::binary(&text)?)?,
        None => native_plan.authenticate(Kernel::binary(&text)?)?,
    };
    let mut s = DagSession::open(DagConfig {
        hbm_bytes: 96 << 20,
        shared_bytes: 2 << 20,
    })?;
    let res = (|| -> Result<()> {
        let code = s.stage_kernel(&k)?;
        let w_data = [weights(false), weights(true)];
        let input = s.alloc_hbm((A + 2 * PAD) as u64)?;
        let outs = [
            s.alloc_hbm((A + 2 * PAD) as u64)?,
            s.alloc_hbm((A + 2 * PAD) as u64)?,
            s.alloc_hbm((A + 2 * PAD) as u64)?,
            s.alloc_hbm((A + 2 * PAD) as u64)?,
            s.alloc_hbm((A + 2 * PAD) as u64)?,
        ];
        let w0 = s.alloc_hbm((B + 2 * PAD) as u64)?;
        let w1 = s.alloc_hbm((B + 2 * PAD) as u64)?;
        let bank0 = s.alloc_sram((B + 2 * PAD) as u64)?;
        let etr_buf = s.alloc_hbm_aligned(ETR_BYTES, 4096)?;
        s.upload(w0, &w_data[0])?;
        s.upload(w1, &w_data[1])?;

        let indep = prepare_independent(&mut s, input, outs[0], outs[1], w0, w1, bank0, code, &k)?;
        let serial = prepare_serial(&mut s, input, &outs, w0, w1, code, &k)?;
        let config = CoreSightConfig::compute_mme_tpc_edma()?;

        for (label, dag, check_indep) in [
            ("independent", &indep, true),
            ("serial", &serial, false),
        ] {
            let inp = data(1, 0, false);
            let poison = guarded(A);
            s.upload(input, &inp)?;
            for &o in &outs {
                s.upload(o, &poison)?;
            }
            // Warmup uninstrumented run
            let _ = s.run_sequence_profiled(&[dag])?;

            // Timed uninstrumented control
            s.upload(input, &inp)?;
            for &o in &outs {
                s.upload(o, &poison)?;
            }
            let plain = s.run_sequence_profiled(&[dag])?;
            let plain_us = plain.wall.as_secs_f64() * 1e6;

            // Timed CoreSight capture
            s.upload(input, &inp)?;
            for &o in &outs {
                s.upload(o, &poison)?;
            }
            let t0 = Instant::now();
            let cs = s.run_sequence_coresight(&[dag], etr_buf, &config)?;
            let cs_outer_us = t0.elapsed().as_secs_f64() * 1e6;
            let cs_inner_us = cs.profile.wall.as_secs_f64() * 1e6;

            // Verify exact numerical output on the CoreSight run
            if check_indep {
                if s.download(outs[0])? != data(1, 0, true) {
                    return Err("independent MME output mismatch".into());
                }
                if s.download(outs[1])? != data(1, 2, false) {
                    return Err("independent TPC output mismatch".into());
                }
            } else if s.download(outs[4])? != data(1, 2, false) {
                return Err("serial final output mismatch".into());
            }

            print_report(label, plain_us, cs_inner_us, cs_outer_us, &cs);
        }
        Ok(())
    })();
    let close = s.close();
    res?;
    close?;
    Ok(())
}
