// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pinned one-vector-per-engine test and identically shaped copy control.
use super::*;
use crate::{
    kernel::Kernel,
    tpc::{
        Authenticated, Coefficients,
        Element::F32,
        H6_VERSION, IndexSpace, KernelSpec,
        Operand::{Input, Output},
        Tensor,
    },
};
use std::time::Instant;

const SPECIAL_PIN: [u8; 48] = [
    0xb8, 0xe, 0x1e, 0x47, 0x1d, 0x84, 0x4, 0x6, 0xb0, 0x52, 0x65, 0xac, 0xa, 0x2b, 0x7b, 0x22,
    0x66, 0xfa, 0x53, 0x56, 0x60, 0xa7, 0xba, 0x3c, 0xa1, 0x27, 0x36, 0x9e, 0x46, 0x83, 0x78, 0x14,
    0xf6, 0x15, 0x1d, 0x54, 0xc6, 0x39, 0xba, 0x16, 0x91, 0x8c, 0xb4, 0xb1, 0xb8, 0xd9, 0x14, 0x70,
];
const CONTROL_PIN: [u8; 48] = [
    0x54, 0x62, 0xcf, 0x7f, 0x9c, 0xbf, 0x48, 0x81, 0xe1, 0x28, 0xa8, 0x9, 0x7e, 0x20, 0x6, 0xde,
    0xa9, 0x6a, 0xd1, 0xc9, 0x42, 0x7c, 0xcd, 0xff, 0x88, 0x7f, 0xe1, 0xa0, 0x19, 0x5e, 0x84, 0x65,
    0x10, 0x1b, 0x61, 0xf1, 0xd3, 0xcd, 0x5c, 0xa5, 0xcd, 0x50, 0x97, 0xc, 0x64, 0x37, 0x4d, 0x89,
];
const SPACE: IndexSpace = IndexSpace {
    base: [0; 5],
    grid: [1, 24, 1, 1, 1],
    box_size: [1; 5],
    first_tpc: 0,
};
const LANES: usize = 64 * 24;
const GUARD_BYTES: usize = 128;
const SLOT: usize = LANES * 4 + GUARD_BYTES * 2;
const RUNS: usize = 17;

fn authenticate(text: &[u8], lookup: bool) -> Result<Authenticated<'_>> {
    let spec = KernelSpec {
        text_sha384: if lookup { SPECIAL_PIN } else { CONTROL_PIN },
        operands: &[Input(F32), Output(F32), Output(F32), Output(F32)],
        scalar_words: 0,
        validate: |tensors, _, space| {
            if *space != SPACE {
                return Err(packets::PacketError::Job);
            }
            for t in tensors {
                if *t != Tensor::dense(t.buffer, &[64, 24])? {
                    return Err(packets::PacketError::Job);
                }
            }
            Ok(())
        },
    };
    let kernel = spec.authenticate(Kernel::binary(text)?)?;
    if kernel.needs_h6() != lookup {
        return Err("unexpected lookup classification".into());
    }
    Ok(kernel)
}

fn input(run: usize) -> Vec<u8> {
    let mut buf = vec![POISON; 4 * SLOT];
    for i in 0..LANES {
        let x = (((i * 157 + run * 23) % 1536) + 1) as f32 / 512.0;
        let p = GUARD_BYTES + 4 * i;
        buf[p..p + 4].copy_from_slice(&x.to_le_bytes());
    }
    buf
}

fn compare(before: &[u8], after: &[u8], lookup: bool) -> Result<[u32; 3]> {
    if after.len() != 4 * SLOT || before.len() != after.len() || before[..SLOT] != after[..SLOT] {
        return Err("input or length changed".into());
    }
    let mut worst = [0; 3];
    for (which, slot) in after[SLOT..].chunks_exact(SLOT).enumerate() {
        if slot[..GUARD_BYTES]
            .iter()
            .chain(&slot[SLOT - GUARD_BYTES..])
            .any(|&v| v != POISON)
        {
            return Err(format!("guard changed for output {which}").into());
        }
        for lane in 0..LANES {
            let p = GUARD_BYTES + lane * 4;
            let x = f32::from_le_bytes(before[p..p + 4].try_into()?) as f64;
            let expected = if lookup {
                [x.tanh(), x.sqrt().recip(), x.sqrt()][which]
            } else {
                x
            };
            let got = f32::from_le_bytes(slot[p..p + 4].try_into()?);
            let error = got.to_bits().abs_diff((expected as f32).to_bits());
            if !got.is_finite() || error > if lookup { 4 } else { 0 } {
                return Err(format!(
                    "output {which} lane {lane}: x={x} got={got} expected={expected} ULP={error}"
                )
                .into());
            }
            worst[which] = worst[which].max(error);
        }
    }
    Ok(worst)
}

/// Offline authentication and scan of both fixtures and the deployed add text.
pub fn special_check(add: &Path, control: &Path, special: &Path, table: &Path) -> Result<()> {
    if crate::tpc::BF16_ADD
        .authenticate(Kernel::binary(&fs::read(add)?)?)?
        .needs_h6()
    {
        return Err("unexpected lookup in add".into());
    }
    authenticate(&fs::read(control)?, false)?;
    authenticate(&fs::read(special)?, true)?;
    Coefficients::verify(H6_VERSION, &fs::read(table)?)?;
    Ok(())
}

/// Supply only the table for a setup-only register audit, only the control
/// text for table-free execution, or the special text and its table.
pub fn special_test(text: Option<&Path>, table: Option<&Path>) -> Result<()> {
    if text.is_none() && table.is_none() {
        return Err("missing fixture".into());
    }
    let bytes = text.map(fs::read).transpose()?;
    let kernel = bytes
        .as_deref()
        .map(|b| authenticate(b, table.is_some()))
        .transpose()?;
    let raw = table.map(fs::read).transpose()?;
    let start = Instant::now();
    let h6 = raw
        .as_deref()
        .map(|b| Coefficients::verify(H6_VERSION, b))
        .transpose()?;
    let hash = start.elapsed();
    let mut ctx = TpcContext::open()?;
    let mut counts = [0; 3];
    if let Some(data) = &h6 {
        let start = Instant::now();
        ctx.install(data)?;
        println!(
            "H6 verified 192 words on 24 TPCs, hash {hash:?}, install and readback {:?}",
            start.elapsed()
        );
        counts = [1, 3, 3];
    }
    if let Some(kernel) = kernel {
        let whole = ctx.data().subspan(0, (4 * SLOT) as u64)?;
        let tensors = (0..4)
            .map(|i| -> Result<_> {
                let span = whole.subspan((i * SLOT + GUARD_BYTES) as u64, (LANES * 4) as u64)?;
                Ok(Tensor::dense(span, &[64, 24])?)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut job = ctx.prepare(&kernel, &tensors, &[], SPACE)?;
        let mut times = [Duration::ZERO; RUNS];
        let mut worst = [0; 3];
        for (run, time) in times.iter_mut().enumerate() {
            let before = input(run);
            job.upload(whole, &before)?;
            *time = job.run()?;
            let errors = compare(&before, &job.download(whole)?, kernel.needs_h6())?;
            for (max, e) in worst.iter_mut().zip(errors) {
                *max = (*max).max(e);
            }
        }
        times[1..].sort_unstable();
        println!(
            "max ULP {worst:?}, prefetch {:?}, resident median {:?} over {} drains",
            times[0],
            (times[8] + times[9]) / 2,
            RUNS - 1
        );
        counts[0] += RUNS as u64;
        counts[1] += 3 + RUNS as u64;
        counts[2] += 3 + RUNS as u64;
    }
    let actual = ctx.completions();
    if actual != counts {
        return Err(format!("completion mismatch {actual:?} vs {counts:?}").into());
    }
    println!("compute/TX/RX {actual:?}");
    ctx.close()
}

#[test]
fn control_checks_every_guard_and_output() {
    let src = input(0);
    let mut dst = src.clone();
    for slot in dst[SLOT..].chunks_exact_mut(SLOT) {
        slot.copy_from_slice(&src[..SLOT]);
    }
    assert_eq!(compare(&src, &dst, false).unwrap(), [0; 3]);
    for i in 0..4 {
        for p in [i * SLOT, i * SLOT + GUARD_BYTES, (i + 1) * SLOT - 1] {
            dst[p] ^= 1;
            assert!(compare(&src, &dst, false).is_err());
            dst[p] ^= 1;
        }
    }
}
