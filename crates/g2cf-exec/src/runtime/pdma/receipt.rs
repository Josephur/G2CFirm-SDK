// SPDX-License-Identifier: MIT OR Apache-2.0
//! Explicit qualification of a single, unfragmented TX FP32 ADD followed by
//! a plain copy. No stock scheduler stream is submitted under this override.
mod vectors;
use super::*;
use crate::pdma::reduce_receipt::{
    BoundedReceiptTrialLayout as Layout, OVERRIDE_TX_RECEIPT_JSON, fp32_add_buffer,
};

pub(super) const CLEAR_SLOT: usize = 6;
pub(super) const CLEAR_SOB: u32 = sync::SM * 8192 + sync::SOB + CLEAR_SLOT as u32;
const EXPECTED: [u32; 8] = [0, 0, 0, 0, 0, 0, 1, 1];
const TX_ADD: super::super::ImagePin = (
    "eng_g2cf_pdma_tx_reduce_fp32_add_receipt.bin",
    &["b97c20142f7254419d3f60b6bd779510999c6356748bedd01941b8f926f80e85"],
);
const _: () = assert!(CLEAR_SLOT == 6 && SLOT == 7 && CLEAR_SOB != RECEIPT);

pub(in crate::runtime) fn check_receipt_images() -> Result<()> {
    check_images(OVERRIDE_TX_RECEIPT_JSON.as_bytes(), &[RX, TX_ADD])
}

/// Check the experimental RX/TX pair, loader and exact profile without opening a card.
pub fn preflight_fp32_add() -> Result<()> {
    validate_environment(Images::PdmaTxReceipt)?;
    check_libraries()?;
    println!("PASS FP32 ADD receipt profile preflight");
    Ok(())
}

pub(super) fn settlement(
    flight: &RingFlight,
    a: &Ctrl,
    counters: [u32; 8],
    b: &Ctrl,
    expected: [u32; 8],
) -> Option<Retirement> {
    if expected != EXPECTED {
        return None;
    }
    let r = flight.confirm_reduce_receipt(
        a,
        RECEIPT,
        counters[SLOT],
        CLEAR_SOB,
        counters[CLEAR_SLOT],
        b,
    )?;
    match r.status {
        Retirement::RetiredClean { .. } if counters == EXPECTED => Some(r.status),
        Retirement::RefusedNoInflight { .. } if counters == [0; 8] => Some(r.status),
        _ => None,
    }
}

fn trial_layout(
    host_base: u64,
    hbm_base: u64,
    ring_core_addr: u32,
    span: u32,
    bytes: u32,
) -> Result<Layout> {
    if span == 0
        || !span.is_multiple_of(PAGE)
        || span > 32 * PAGE
        || bytes > span
        || !bytes.is_multiple_of(128)
        || bytes == 0
    {
        return Err("invalid FP32 trial size".into());
    }
    let layout = Layout {
        host_base,
        hbm_base,
        ring_core_addr,
        total_bytes: 2 * span + 3 * PAGE,
        target_offset: PAGE,
        target_bytes: bytes,
        after_offset: span + 2 * PAGE,
        after_bytes: bytes,
        alignment: 128,
        comp_sob: RECEIPT,
        clear_sob: CLEAR_SOB,
    };
    layout
        .validate()
        .map_err(|e| format!("FP32 trial layout {e:?}"))?;
    Ok(layout)
}

// Small dyadic values exercise both signs with no dependence on rounding,
// denormal or NaN policy. Every lane distinguishes ADD from a plain copy.
fn patterns(layout: Layout, seed: u32) -> [Vec<u8>; 3] {
    let mut initial = vec![0; layout.total_bytes as usize];
    for (i, word) in initial.chunks_exact_mut(4).enumerate() {
        let bits = (i as u32).wrapping_mul(0xb5297a4d) ^ seed;
        word.copy_from_slice(&bits.to_le_bytes());
    }
    let mut input = vec![0xa5; initial.len()];
    let mut plain = vec![0x5a; initial.len()];
    for lane in 0..layout.target_bytes / 4 {
        let x = (lane.wrapping_mul(43) ^ seed) % 193;
        let sign = if lane & 1 == 0 { -1.0 } else { 1.0 };
        let a = sign * (1.0 + x as f32 / 256.0);
        let b = if lane & 2 == 0 { -0.375f32 } else { 0.125 };
        let off = (layout.target_offset + 4 * lane) as usize;
        let after = (layout.after_offset + 4 * lane) as usize;
        initial[off..off + 4].copy_from_slice(&a.to_le_bytes());
        input[off..off + 4].copy_from_slice(&b.to_le_bytes());
        initial[after..after + 4].copy_from_slice(&(a * -2.0).to_le_bytes());
        plain[after..after + 4].copy_from_slice(&(b * 4.0).to_le_bytes());
    }
    [initial, input, plain]
}

fn check_rx(dev: &Device, s: &Storage, rx: &mut Worker, expected: &[u8]) -> Result<()> {
    let poison: Vec<u8> = expected.iter().map(|x| !x).collect();
    s.put_host(&poison)?;
    rx.submit(
        dev,
        s,
        0,
        &[job(
            Direction::Dev2Host,
            s.hbm,
            s.bounce.info.device_address,
            s.bytes,
            false,
        )],
    )?;
    s.verify_host(expected)
}

fn exercise(dev: &mut Device, sweep: bool) -> Result<()> {
    let mut tx = Worker::discover_checked(dev, Role::Tx, Ctrl::is_ready_for_tx_reduce_receipt)?;
    let mut rx = Worker::discover(dev, Role::Rx)?;
    let span = if sweep { 32 * PAGE } else { PAGE };
    let size = 2 * span + 3 * PAGE;
    let hbm = dev.allocate(c"global_hbm", size.into(), PAGE.into())?;
    let s = Storage::new(dev, hbm.info.device_address, size)?;
    let low = p::sob_id_to_lbw_lo(CLEAR_SOB).ok_or("bad clear receipt")?;
    if s.sync.pool.sob_address(CLEAR_SLOT as u32)?
        != (u64::from(p::G2_LBW_HI32) << 32) | u64::from(low)
    {
        return Err("unverified PDMA clear SOB".into());
    }
    // Reopen the minimum case after large transfers. Exercise the
    // rounding vectors separately from the exactly representable sums.
    enum Case {
        Exact(u32),
        Vectors,
    }
    use Case::*;
    let single = [Exact(128)];
    let all = [
        Exact(128),
        Exact(PAGE),
        Exact(PAGE + 128),
        Exact(16 * PAGE),
        Exact(span),
        Vectors,
        Exact(128),
    ];
    let cases: &[Case] = if sweep { &all } else { &single };
    for (idx, case) in cases.iter().enumerate() {
        let n = match *case {
            Exact(n) => n,
            Vectors => 4 * vectors::LANES,
        };
        let layout = trial_layout(
            s.bounce.info.device_address,
            s.hbm,
            s.page.info.core_address,
            span,
            n,
        )?;
        if layout.total_bytes != s.bytes {
            return Err("PDMA trial coverage".into());
        }
        let first = tx
            .last
            .ack
            .checked_add(1)
            .filter(|v| *v <= u32::MAX - 2)
            .ok_or("TX sequence")?;
        let commands = [
            layout.build_plain_before(first),
            layout.build_reduce_fp32_add(first + 1),
            layout.build_plain_after(first + 2),
        ];
        let mut inputs = patterns(layout, 0xc3d4_2f51 ^ (idx as u32 * 137));
        if matches!(case, Vectors) {
            let [old, addend, _] = &mut inputs;
            let off = layout.target_offset as usize;
            for i in 0..vectors::LANES {
                let (a, b) = vectors::operands(i);
                let pos = off + 4 * i as usize;
                old[pos..pos + 4].copy_from_slice(&a.to_le_bytes());
                addend[pos..pos + 4].copy_from_slice(&b.to_le_bytes());
            }
        }
        let mut expected = inputs[0].clone();
        let off = layout.target_offset as usize;
        let after = layout.after_offset as usize;
        let target = off..off + n as usize;
        let overwrite = after..after + n as usize;
        let (sum, _) = fp32_add_buffer(&expected[target.clone()], &inputs[1][target.clone()])?;
        for (phase, (cmd, host)) in commands.into_iter().zip(inputs).enumerate() {
            let (ring, cmd) = cmd.map_err(|e| format!("TX phase {phase} {e:?}"))?;
            if ring.entry[0].sob != RECEIPT
                || ring.entry[0].context_id() != 0
                || ring.entry[0].is_reduce_fp32_add() != (phase == 1)
                || ring.reduce_clear_sob() != (phase == 1).then_some(CLEAR_SOB)
                || cmd.ring_addr != s.page.info.core_address
            {
                return Err("unexpected TX trial descriptor".into());
            }
            s.put_host(&host)?;
            let before = tx.quiescent(&s, [0; 8])?;
            let flight = layout
                .track_flight(&before, &ring, cmd)
                .map_err(|e| format!("TX trial publication {e:?}"))?;
            tx.publish(dev, &s, &ring, cmd, flight, [0; 8])?;
            s.verify_host(&host)?;
            if phase == 1 {
                expected[target.clone()].copy_from_slice(&sum);
            } else if phase == 2 {
                expected[overwrite.clone()].copy_from_slice(&host[overwrite.clone()]);
            }
            check_rx(dev, &s, &mut rx, &expected)
                .map_err(|e| format!("trial {idx} phase {phase} RX readback {e}"))?;
        }
        let steps = 3 * (idx as u32 + 1);
        for worker in [&tx, &rx] {
            let ctrl = worker.quiescent(&s, [0; 8])?;
            if [ctrl.seq, ctrl.ack, ctrl.completed_ops, ctrl.issued_chunks] != [steps; 4] {
                return Err("PDMA unexpected final generation or operation counts".into());
            }
        }
        if matches!(case, Vectors) {
            println!(
                "PASS FP32 bit patterns pairs={} boundary=4096 midpoint=7168 cancellation=7168 mixed=14336",
                vectors::LANES
            );
        }
        println!(
            "PASS PDMA TX FP32 ADD bytes={n} lanes={} plain_after={n} checked_bytes={} tx={steps} rx={steps} sobs=zero",
            n / 4,
            3 * size
        );
    }
    Ok(())
}

/// Explicit experimental TX profile. Each trial checks the entire HBM window
/// after seeding, adding and performing a subsequent independent plain copy.
pub fn fp32_add_trial(sweep: bool) -> Result<()> {
    Device::scoped(Images::PdmaTxReceipt, |dev| exercise(dev, sweep))
}

#[cfg(test)]
mod tests;
