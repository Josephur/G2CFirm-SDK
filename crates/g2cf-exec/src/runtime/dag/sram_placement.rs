// SPDX-License-Identifier: MIT OR Apache-2.0
//! Same-schedule A/B harness for stock SCAL TPC NOP barrier placement.
//!
//! Compares `full-sram.json` (`tpc_barrier_in_sram: false`, 48 MiB caller SRAM,
//! SCAL TPC NOP kernel in `global_hbm`) against `stock-sram.json`
//! (`tpc_barrier_in_sram: true`, 48 MiB - 2 KiB caller SRAM, SCAL TPC NOP
//! kernel in the reserved top 2 KiB of SRAM) on identical guarded stock
//! `BF16_ADD` queues (`1-box`, `16-box` FIXED `first_tpc=0`, `24-box`) with
//! identical allocations, identical command images, and complete readback.
use super::*;
use crate::{
    arena::SCAL_BARRIER_BYTES,
    kernel::Kernel,
    packets::dag::Operation,
    tpc::{BF16_ADD, Cache, IndexSpace, Tensor},
    trace::Engine,
};
use g2cf_proto::crypto::sha256;
use std::time::Instant;

/// Dense BF16 row count divisible by 1, 16, and 24 for uniform box geometry.
const ROWS: u32 = 96;
const BYTES: usize = ROWS as usize * 256;
const GUARD: usize = 4096;
const PITCH: usize = BYTES + 2 * GUARD;
const N: usize = 24;
const BUFFER_BYTES: u64 = ((N + 1) * PITCH) as u64;
const WARM: usize = 4;
const TIMED: usize = 63;
const BOX_CASES: [u32; 3] = [1, 16, 24];

/// Caller-selected SCAL SRAM placement arm for same-schedule A/B runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SramPlacement {
    /// `full-sram.json`: `tpc_barrier_in_sram: false`, full 48 MiB caller SRAM.
    Full,
    /// `stock-sram.json`: `tpc_barrier_in_sram: true`, lower 48 MiB - 2 KiB caller SRAM.
    Stock,
}

impl SramPlacement {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Full => "full-sram",
            Self::Stock => "stock-sram",
        }
    }

    pub const fn config_name(self) -> &'static str {
        match self {
            Self::Full => "full-sram.json",
            Self::Stock => "stock-sram.json",
        }
    }

    pub const fn expected_sram_bytes(self) -> u64 {
        match self {
            Self::Full => SRAM_BYTES,
            Self::Stock => SRAM_BYTES - SCAL_BARRIER_BYTES,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Schedule {
    Single,
    Train,
}

impl Schedule {
    const fn label(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Train => "train",
        }
    }

    const fn list_count(self) -> usize {
        match self {
            Self::Single => N,
            Self::Train => N.div_ceil(8),
        }
    }

    fn expected_trains(self) -> Vec<u8> {
        match self {
            Self::Single => Vec::new(),
            Self::Train => (0..N)
                .step_by(8)
                .map(|i| (N - i).min(8) as u8)
                .filter(|&w| w > 1)
                .collect(),
        }
    }
}

fn bf16_bits(value: usize) -> u16 {
    ((value as f32).to_bits() >> 16) as u16
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for b in sha256(bytes) {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn bind_queue(
    b: &DagBinder<'_>,
    code: StagedKernel,
    kernel: &Authenticated<'_>,
    rows: ResidentBuffer,
    boxes: u32,
) -> Result<Vec<Node>> {
    if boxes == 0 || boxes > 24 || !ROWS.is_multiple_of(boxes) {
        return Err(format!("invalid box count {boxes} for {ROWS} rows").into());
    }
    let box_rows = ROWS / boxes;
    let mut nodes = Vec::with_capacity(N);
    for i in 0..N {
        let tensor = |slot: usize| -> Result<Tensor> {
            let span = rows.subspan((slot * PITCH + GUARD) as u64, BYTES as u64)?;
            Ok(Tensor::dense(span, &[128, ROWS])?)
        };
        let bias = [u32::from(bf16_bits(1 + i % 3))];
        let launch = b.tpc_launch(
            code,
            kernel,
            &[tensor(i)?, tensor(i + 1)?],
            &bias,
            IndexSpace {
                base: [0; 5],
                grid: [1, ROWS, 1, 1, 1],
                box_size: [1, box_rows, 1, 1, 1],
                first_tpc: 0,
            },
            if i == 0 {
                Cache::Prefetch
            } else {
                Cache::Resident
            },
        )?;
        nodes.push(Node {
            op: Operation::Tpc(launch),
            after: i.checked_sub(1).into_iter().collect(),
        });
    }
    Ok(nodes)
}

fn trial_buffers(seed: usize) -> (Vec<u8>, Vec<u8>) {
    let mut expected = vec![0xa5; BUFFER_BYTES as usize];
    let mut values: Vec<_> = (0..BYTES / 2)
        .map(|j| 1 + (seed * 13 + j * 17) % 97)
        .collect();
    for (slot, buf) in expected.chunks_exact_mut(PITCH).take(N + 1).enumerate() {
        let dst = &mut buf[GUARD..PITCH - GUARD];
        for (v, word) in values.iter_mut().zip(dst.chunks_exact_mut(2)) {
            if slot >= 1 {
                *v += 1 + (slot - 1) % 3;
            }
            word.copy_from_slice(&bf16_bits(*v).to_le_bytes());
        }
    }
    let mut input = expected.clone();
    input[PITCH..].fill(0xa5);
    (input, expected)
}

fn verify_plan(plan: &PreparedDag, schedule: Schedule) -> Result<()> {
    let count = schedule.list_count() as u32;
    let widths = schedule.expected_trains();
    if plan.tpc_train_lengths() != widths.as_slice()
        || plan.window_increments() != [3 * count - 2]
        || plan.counters() != [0, 24 * (count - 1)]
    {
        return Err(format!(
            "unexpected {} plan: trains={:?} increments={:?} counters={:?}",
            schedule.label(),
            plan.tpc_train_lengths(),
            plan.window_increments(),
            plan.counters()
        )
        .into());
    }
    Ok(())
}

fn rank_envelope_stats(workers: &[WorkerInterval], boxes: u32) -> (u64, Option<u64>) {
    let mut active_max = 0u64;
    let mut idle_max: Option<u64> = None;
    for w in workers {
        let ticks = w.interval.end.wrapping_sub(w.interval.start);
        if w.rank < boxes {
            active_max = active_max.max(ticks);
        } else {
            idle_max = Some(idle_max.map_or(ticks, |prev| prev.max(ticks)));
        }
    }
    (active_max, idle_max)
}

fn run_case(
    s: &mut DagSession,
    placement: SramPlacement,
    code: StagedKernel,
    kernel: &Authenticated<'_>,
    rows: ResidentBuffer,
    boxes: u32,
) -> Result<()> {
    let free = s.free_command_pages();
    for schedule in [Schedule::Single, Schedule::Train] {
        let bind = |b: &DagBinder<'_>| bind_queue(b, code, kernel, rows, boxes);
        let plan = match schedule {
            Schedule::Single => s.prepare_fused(bind)?,
            Schedule::Train => s.prepare_tpc_trains(bind)?,
        };
        verify_plan(&plan, schedule)?;
        let image_sha256 = sha256_hex(plan.image_bytes());
        let expected_workers = schedule.list_count() * 24;
        let mut host = Vec::with_capacity(TIMED);
        let mut drain = Vec::with_capacity(TIMED);
        let mut device_span_ticks = None;
        let mut qman_summary = None;

        let trials = WARM + TIMED;
        for step in 0..trials + 2 {
            let (input, reference) = trial_buffers(step + boxes as usize * 100);
            s.upload(rows, &input)?;
            let before = s.completions();
            let report = if step == trials {
                let profile = s.run_sequence_traced(&[&plan])?;
                let run = &profile.runs[0];
                let markers = run.device.ok_or("missing stock device markers")?;
                device_span_ticks = Some(markers.span_ticks);
                run.report
            } else if step == trials + 1 {
                let queues = s.run_sequence_queues(&[&plan])?;
                if queues.workers.len() != expected_workers {
                    return Err(format!(
                        "missing stock worker markers: got {}, expected {expected_workers}",
                        queues.workers.len()
                    )
                    .into());
                }
                let c = &queues.coverage;
                let (active_max, idle_max) = rank_envelope_stats(&queues.workers, boxes);
                qman_summary = Some((
                    queues.workers.len(),
                    c.span_ticks,
                    c.union_ticks(Engine::Tpc),
                    c.ticks[0],
                    active_max,
                    idle_max,
                ));
                queues.profile.runs[0].report
            } else {
                let start = Instant::now();
                let r = s.run(&plan)?;
                let elapsed = start.elapsed();
                if step >= WARM {
                    host.push(elapsed);
                    drain.push(r.submit_to_drain);
                }
                r
            };
            let tx = u64::from(step >= trials);
            if s.completions()
                != [
                    before[0] + u64::from(plan.increments()),
                    before[1] + tx,
                    before[2] + 2 * tx,
                ]
                || report.compute_increments != plan.increments()
                || report.sobs[..2] != plan.counters()
                || (
                    report.mme_passthrough,
                    report.mme_patched,
                    report.mme_skipped,
                ) != (0, 0, 0)
            {
                return Err(format!("stock placement accounting {report:?}").into());
            }
            let got = s.download(rows)?;
            if got.len() != reference.len() {
                return Err("stock placement readback length mismatch".into());
            }
            if let Some(i) = got.iter().zip(&reference).position(|(a, b)| a != b) {
                return Err(format!(
                    "{} boxes={boxes} {} slot={} offset={}, got {} expected {}",
                    placement.label(),
                    schedule.label(),
                    i / PITCH,
                    i % PITCH,
                    got[i],
                    reference[i]
                )
                .into());
            }
        }

        let tag = format!("{} boxes={boxes} {}", placement.label(), schedule.label());
        compute::report_distribution(&format!("{tag} host"), host);
        compute::report_distribution(&format!("{tag} submit-to-drain"), drain);
        let span_ticks = device_span_ticks.ok_or("missing device marker span")?;
        let (workers, q_span, q_tpc, q_uncovered, active_max, idle_max) =
            qman_summary.ok_or("missing QMAN queue coverage")?;
        let idle_str = idle_max.map_or_else(|| "none".to_string(), |v| v.to_string());
        println!(
            "PASS {tag} first_tpc=0 rows={ROWS} n={N} CG={} counters={:?} pages={} cmd_va=0x{:x} cmd_sha256={image_sha256} device_span_ticks={span_ticks} qman_workers={workers} qman_span_ticks={q_span} qman_tpc_ticks={q_tpc} qman_uncovered_ticks={q_uncovered} active_rank_max_ticks={active_max} idle_rank_max_ticks={idle_str}",
            plan.increments(),
            plan.counters(),
            plan.command_pages(),
            plan.command_span().address(),
        );
        s.verify_program(&plan)?;
        s.release(plan)?;
    }
    if s.free_command_pages() != free {
        return Err("command page leak in SRAM placement sweep".into());
    }
    Ok(())
}

/// Run the guarded stock-only 1-box, 16-box FIXED `first_tpc=0`, and 24-box
/// queues under the requested SCAL SRAM placement (`full-sram.json` or
/// `stock-sram.json`) with identical allocations and schedules.
pub fn sram_placement_sweep(add: &Path, placement: SramPlacement, reverse: bool) -> Result<()> {
    let text = fs::read(add)?;
    let kernel = BF16_ADD.authenticate(Kernel::binary(&text)?)?;
    let mut s = match placement {
        SramPlacement::Full => DagSession::open(DagConfig::default())?,
        SramPlacement::Stock => DagSession::open_stock_sram(DagConfig::default())?,
    };
    if s.sram_capacity() != placement.expected_sram_bytes() {
        return Err(format!(
            "SRAM capacity mismatch for {}: got {}, expected {}",
            placement.label(),
            s.sram_capacity(),
            placement.expected_sram_bytes()
        )
        .into());
    }
    let code = s.stage_kernel(&kernel)?;
    let rows = s.alloc_sram(BUFFER_BYTES)?;
    let free = s.free_command_pages();
    let pi = s.compute_pi();
    println!(
        "SRAM placement={} cfg={} sram_capacity={} sram_remaining={} rows_va=0x{:x} rows_bytes={} kernel_va=0x{:x} reverse={reverse}",
        placement.label(),
        placement.config_name(),
        s.sram_capacity(),
        s.sram_remaining(),
        rows.address(),
        rows.bytes(),
        code.span().address(),
    );

    let mut cases = BOX_CASES;
    if reverse {
        cases.reverse();
    }
    for boxes in cases {
        run_case(&mut s, placement, code, &kernel, rows, boxes)?;
    }

    let pi_bytes = s.compute_pi().wrapping_sub(pi);
    if u64::from(pi_bytes) <= CCB || s.free_command_pages() != free {
        return Err("SRAM placement rollover or command-page release failure".into());
    }
    s.check_kernel_image(code, &kernel.image())?;
    println!(
        "PASS {} placement sweep PI+{pi_bytes} CG={:?} sram_capacity={} rows_va=0x{:x}",
        placement.label(),
        s.completions(),
        s.sram_capacity(),
        rows.address(),
    );
    s.close()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::dag::session::tests::OfflineState;
    use g2cf_proto::{crypto::sha384, mem_map::SRAM_BASE_ADDR};

    fn test_add_kernel() -> Authenticated<'static> {
        static TEXT: [u8; 32] = [0; 32];
        let mut spec = BF16_ADD;
        spec.text_sha384 = sha384(&TEXT);
        spec.authenticate(Kernel::binary(&TEXT).unwrap()).unwrap()
    }

    #[test]
    fn placement_metadata_matches_scal_contracts() {
        assert_eq!(SramPlacement::Full.label(), "full-sram");
        assert_eq!(SramPlacement::Full.config_name(), "full-sram.json");
        assert_eq!(SramPlacement::Full.expected_sram_bytes(), SRAM_BYTES);
        assert_eq!(SramPlacement::Stock.label(), "stock-sram");
        assert_eq!(SramPlacement::Stock.config_name(), "stock-sram.json");
        assert_eq!(
            SramPlacement::Stock.expected_sram_bytes(),
            SRAM_BYTES - SCAL_BARRIER_BYTES
        );
        const { assert!(BUFFER_BYTES < SRAM_BYTES - SCAL_BARRIER_BYTES) };
    }

    #[test]
    fn all_queues_build_byte_identical_programs_across_full_and_stock_sram() {
        let usable = SRAM_BYTES - SCAL_BARRIER_BYTES;
        let reserved_top = Arena::sram(SRAM_BYTES)
            .unwrap()
            .backing()
            .subspan(usable, SCAL_BARRIER_BYTES)
            .unwrap();
        let kernel = test_add_kernel();

        let cfg = DagConfig::default();
        let mut full = OfflineState::new(4 << 20, cfg.shared_bytes, SRAM_BYTES);
        let mut stock = OfflineState::new(4 << 20, cfg.shared_bytes, usable);
        let code_full = full.stage(&kernel);
        let code_stock = stock.stage(&kernel);
        assert_eq!(code_full.span().address(), code_stock.span().address());

        let rows_full = full.alloc_sram(BUFFER_BYTES).unwrap();
        let rows_stock = stock.alloc_sram(BUFFER_BYTES).unwrap();
        assert_eq!(rows_full.address(), SRAM_BASE_ADDR);
        assert_eq!(rows_full.address(), rows_stock.address());
        assert_eq!(rows_full.bytes(), rows_stock.bytes());
        assert!(!rows_stock.span().overlaps(reserved_top));
        let free_full = full.free_command_pages();
        let free_stock = stock.free_command_pages();
        assert_eq!(free_full, free_stock);

        for boxes in BOX_CASES {
            let nodes_full = {
                let b = full.binder();
                bind_queue(&b, code_full, &kernel, rows_full, boxes).unwrap()
            };
            let nodes_stock = {
                let b = stock.binder();
                bind_queue(&b, code_stock, &kernel, rows_stock, boxes).unwrap()
            };
            assert_eq!(nodes_full.len(), N);
            assert_eq!(nodes_stock.len(), N);
            // Verify every partial/full launch uses FIXED first_tpc = 0 and no rotation.
            for (idx, node) in nodes_stock.iter().enumerate() {
                let Operation::Tpc(launch) = &node.op else {
                    panic!("expected TPC node");
                };
                assert_eq!(launch.context()[15] & 0xff, 0, "first_tpc must stay 0");
                assert_eq!(launch.context()[6], ROWS);
                assert_eq!(launch.context()[11], ROWS / boxes);
                assert_eq!(
                    launch.program(),
                    match &nodes_full[idx].op {
                        Operation::Tpc(other) => other.program(),
                        _ => unreachable!(),
                    }
                );
            }

            for (schedule, trains) in [(Schedule::Single, false), (Schedule::Train, true)] {
                let p_full = full.prepare_fused(&nodes_full, trains).unwrap();
                let p_stock = stock.prepare_fused(&nodes_stock, trains).unwrap();
                verify_plan(&p_full, schedule).unwrap();
                verify_plan(&p_stock, schedule).unwrap();
                assert_eq!(p_full.command_span(), p_stock.command_span());
                assert_eq!(p_full.command_pages(), p_stock.command_pages());
                assert_eq!(p_full.increments(), p_stock.increments());
                assert_eq!(p_full.counters(), p_stock.counters());
                assert_eq!(p_full.tpc_train_lengths(), p_stock.tpc_train_lengths());
                assert_eq!(p_full.image_bytes(), p_stock.image_bytes());
                assert_eq!(
                    sha256_hex(p_full.image_bytes()),
                    sha256_hex(p_stock.image_bytes())
                );
                let (mark_full, queue_full) = full.trace_images(&p_full).unwrap();
                let (mark_stock, queue_stock) = stock.trace_images(&p_stock).unwrap();
                assert_eq!(mark_full, mark_stock);
                assert_eq!(queue_full, queue_stock);
                full.release(p_full).unwrap();
                stock.release(p_stock).unwrap();
                assert_eq!(full.free_command_pages(), free_full);
                assert_eq!(stock.free_command_pages(), free_stock);
            }
        }
    }

    #[test]
    fn trial_reference_and_guards_are_exact_and_poisoned() {
        let (input, expected) = trial_buffers(7);
        assert_eq!(input.len(), BUFFER_BYTES as usize);
        assert_eq!(expected.len(), BUFFER_BYTES as usize);
        // Input slot 0 matches expected slot 0; output slots 1..=N start poisoned.
        assert_eq!(&input[..PITCH], &expected[..PITCH]);
        assert!(input[PITCH..].iter().all(|&b| b == 0xa5));
        // All 4 KiB leading and trailing guards remain poisoned across every slot.
        for slot in 0..=N {
            let chunk = &expected[slot * PITCH..(slot + 1) * PITCH];
            assert!(chunk[..GUARD].iter().all(|&b| b == 0xa5));
            assert!(chunk[PITCH - GUARD..].iter().all(|&b| b == 0xa5));
        }
        // Check first lane integer progression across all 24 adds:
        // seed=7, j=0 -> v0 = 1 + (7*13) % 97 = 92; biases cycle 1,2,3 (sum 6 per 3 ops, 48 over 24 ops).
        let read_lane0 = |slot: usize| -> u16 {
            let off = slot * PITCH + GUARD;
            u16::from_le_bytes([expected[off], expected[off + 1]])
        };
        assert_eq!(read_lane0(0), bf16_bits(92));
        assert_eq!(read_lane0(1), bf16_bits(93));
        assert_eq!(read_lane0(2), bf16_bits(95));
        assert_eq!(read_lane0(3), bf16_bits(98));
        assert_eq!(read_lane0(N), bf16_bits(92 + 48));
    }

    #[test]
    fn rejects_invalid_box_counts() {
        let kernel = test_add_kernel();
        let mut stock =
            OfflineState::new(4 << 20, MIN_SHARED_BYTES, SRAM_BYTES - SCAL_BARRIER_BYTES);
        let code = stock.stage(&kernel);
        let rows = stock.alloc_sram(BUFFER_BYTES).unwrap();
        let b = stock.binder();
        for bad in [0, 5, 25] {
            assert!(bind_queue(&b, code, &kernel, rows, bad).is_err());
        }
    }

    #[test]
    fn rank_envelope_stats_splits_active_and_idle_ranks() {
        use crate::trace::Interval;
        let workers: Vec<_> = (0..24u32)
            .map(|rank| WorkerInterval {
                program: 0,
                dispatch: 0,
                rank,
                interval: Interval {
                    engine: Engine::Tpc,
                    start: u64::MAX - 5,
                    end: (u64::MAX - 5).wrapping_add(10 + u64::from(rank)),
                },
            })
            .collect();
        assert_eq!(rank_envelope_stats(&workers, 1), (10, Some(33)));
        assert_eq!(rank_envelope_stats(&workers, 16), (25, Some(33)));
        assert_eq!(rank_envelope_stats(&workers, 24), (33, None));
    }
}
