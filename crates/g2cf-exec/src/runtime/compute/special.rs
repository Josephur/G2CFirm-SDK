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
const RECIP_EXP_PIN: [u8; 48] = [
    0xd9, 0xef, 0x60, 0x2f, 0x44, 0x2a, 0x9e, 0xc1, 0x25, 0x40, 0x58, 0xda, 0xef, 0x7a, 0x3d, 0x7f,
    0x31, 0x1a, 0x00, 0x32, 0x19, 0x95, 0x38, 0x57, 0xb5, 0x4c, 0x90, 0x94, 0xc6, 0x1e, 0x8b, 0xf9,
    0x4a, 0x5a, 0xee, 0xc8, 0xec, 0x72, 0x97, 0x48, 0x92, 0xfb, 0x23, 0xdc, 0xbd, 0xad, 0x0b, 0x50,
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
const ENGINES: usize = 24;
const LANES: usize = 64 * ENGINES;
const GUARD_BYTES: usize = 128;
const SLOT: usize = LANES * 4 + GUARD_BYTES * 2;
const RUNS: usize = 17;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fixture {
    Control,
    Special,
    RecipExp,
}

impl Fixture {
    fn reference(self, x: f64) -> [f64; 3] {
        match self {
            Self::Control => [x; 3],
            Self::Special => [x.tanh(), x.sqrt().recip(), x.sqrt()],
            Self::RecipExp => [x.recip(), x.exp(), 1.0 / (1.0 + (-x).exp())],
        }
    }
}

fn authenticate(text: &[u8], lookup: bool) -> Result<(Fixture, Authenticated<'_>)> {
    let binary = Kernel::binary(text)?;
    // Select the numerical contract by pin, independent of the filename.
    let (fixture, text_sha384) = match (lookup, g2cf_proto::crypto::sha384(text)) {
        (false, CONTROL_PIN) => (Fixture::Control, CONTROL_PIN),
        (true, SPECIAL_PIN) => (Fixture::Special, SPECIAL_PIN),
        (true, RECIP_EXP_PIN) => (Fixture::RecipExp, RECIP_EXP_PIN),
        _ => return Err("unexpected special function fixture".into()),
    };
    let spec = KernelSpec {
        text_sha384,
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
    let kernel = spec.authenticate(binary)?;
    if kernel.needs_h6() != lookup {
        return Err("unexpected lookup classification".into());
    }
    Ok((fixture, kernel))
}

pub(crate) fn authenticate_special(text: &[u8]) -> Result<Authenticated<'_>> {
    let (fixture, kernel) = authenticate(text, true)?;
    if fixture != Fixture::Special {
        return Err("expected tanh/rsqrt/sqrt special fixture".into());
    }
    Ok(kernel)
}

fn input(run: usize, fixture: Fixture) -> Vec<u8> {
    let mut buf = vec![POISON; 4 * SLOT];
    for i in 0..LANES {
        let n = (i * 157 + run * 23) % LANES;
        let x = match fixture {
            Fixture::Special => (n + 1) as f32 / 512.0,
            Fixture::Control | Fixture::RecipExp => {
                let magnitude = (n / 2 + 1) as f32 / 128.0;
                if n.is_multiple_of(2) {
                    magnitude
                } else {
                    -magnitude
                }
            }
        };
        let p = GUARD_BYTES + 4 * i;
        buf[p..p + 4].copy_from_slice(&x.to_le_bytes());
    }
    buf
}

#[derive(Default)]
struct Measurements {
    ulp: [u32; 3],
    sigmoid_abs: f64,
    vectors: [usize; ENGINES],
}

impl Measurements {
    fn compare(&mut self, before: &[u8], after: &[u8], fixture: Fixture) -> Result<()> {
        if after.len() != 4 * SLOT || before.len() != after.len() || before[..SLOT] != after[..SLOT]
        {
            return Err("input or length changed".into());
        }
        for (which, slot) in after[SLOT..].chunks_exact(SLOT).enumerate() {
            if slot[..GUARD_BYTES]
                .iter()
                .chain(&slot[SLOT - GUARD_BYTES..])
                .any(|&v| v != POISON)
            {
                return Err(format!("guard changed for output {which}").into());
            }
        }
        // Each rank owns one vector. Count it only after all three outputs pass.
        for (rank, count) in self.vectors.iter_mut().enumerate() {
            for lane in rank * 64..(rank + 1) * 64 {
                let p = GUARD_BYTES + lane * 4;
                let x = f32::from_le_bytes(before[p..p + 4].try_into()?) as f64;
                for (which, expected) in fixture.reference(x).into_iter().enumerate() {
                    let q = (which + 1) * SLOT + p;
                    let got = f32::from_le_bytes(after[q..q + 4].try_into()?);
                    let error = got.to_bits().abs_diff((expected as f32).to_bits());
                    let passes = match (fixture, which) {
                        (Fixture::Control, _) => error == 0,
                        // The tanh-based sigmoid loses relative precision near zero.
                        (Fixture::RecipExp, 2) => {
                            let abs = (f64::from(got) - expected).abs();
                            self.sigmoid_abs = self.sigmoid_abs.max(abs);
                            abs <= f64::from(f32::EPSILON)
                        }
                        _ => error <= 4,
                    };
                    if !got.is_finite() || !passes {
                        return Err(format!(
                            "output {which} lane {lane}: x={x} got={got} expected={expected} ULP={error}"
                        ).into());
                    }
                    self.ulp[which] = self.ulp[which].max(error);
                }
            }
            *count += 1;
        }
        Ok(())
    }
}

/// Offline authentication and scan of the control, either lookup fixture and add text.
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
    if let Some((fixture, kernel)) = kernel {
        let whole = ctx.data().subspan(0, (4 * SLOT) as u64)?;
        let tensors = (0..4)
            .map(|i| -> Result<_> {
                let span = whole.subspan((i * SLOT + GUARD_BYTES) as u64, (LANES * 4) as u64)?;
                Ok(Tensor::dense(span, &[64, 24])?)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut job = ctx.prepare(&kernel, &tensors, &[], SPACE)?;
        let mut times = [Duration::ZERO; RUNS];
        let mut measured = Measurements::default();
        for (run, time) in times.iter_mut().enumerate() {
            let before = input(run, fixture);
            job.upload(whole, &before)?;
            *time = job.run()?;
            measured.compare(&before, &job.download(whole)?, fixture)?;
        }
        if measured.vectors != [RUNS; ENGINES] {
            return Err("missing TPC results".into());
        }
        println!(
            "{fixture:?} verified vectors by TPC rank {:?}",
            measured.vectors
        );
        if fixture == Fixture::RecipExp {
            println!("max sigmoid absolute error {:.9e}", measured.sigmoid_abs);
        }
        times[1..].sort_unstable();
        println!(
            "max ULP {:?}, prefetch {:?}, resident median {:?} over {} drains",
            measured.ulp,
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
    let src = input(0, Fixture::Control);
    let mut dst = src.clone();
    for slot in dst[SLOT..].chunks_exact_mut(SLOT) {
        slot.copy_from_slice(&src[..SLOT]);
    }
    let mut measured = Measurements::default();
    measured.compare(&src, &dst, Fixture::Control).unwrap();
    assert_eq!(measured.ulp, [0; 3]);
    for i in 0..4 {
        for p in [i * SLOT, i * SLOT + GUARD_BYTES, (i + 1) * SLOT - 1] {
            dst[p] ^= 1;
            assert!(measured.compare(&src, &dst, Fixture::Control).is_err());
            dst[p] ^= 1;
        }
    }
}

#[test]
fn signed_grid_and_recip_exp_error_limits() {
    let src = input(0, Fixture::RecipExp);
    assert_eq!(src, input(0, Fixture::Control));
    let mut dst = src.clone();
    let mut seen = [false; LANES];
    for lane in 0..LANES {
        let p = GUARD_BYTES + lane * 4;
        let x = f32::from_le_bytes(src[p..p + 4].try_into().unwrap()) as f64;
        let n = x.abs() * 128.0;
        assert_eq!(n.fract(), 0.0);
        assert!((1.0..=768.0).contains(&n));
        seen[2 * (n as usize - 1) + usize::from(x < 0.0)] = true;
        for (which, y) in [1.0 / x, x.exp(), 1.0 / (1.0 + (-x).exp())]
            .into_iter()
            .enumerate()
        {
            let q = (which + 1) * SLOT + p;
            dst[q..q + 4].copy_from_slice(&(y as f32).to_le_bytes());
        }
    }
    assert!(seen.into_iter().all(|x| x));
    let check = |bytes: &[u8]| Measurements::default().compare(&src, bytes, Fixture::RecipExp);
    check(&dst).unwrap();
    for slot in 1..=3 {
        let p = slot * SLOT + GUARD_BYTES + 4 * (LANES - 1);
        let orig = f32::from_le_bytes(dst[p..p + 4].try_into().unwrap());
        let wrong = if slot == 3 {
            orig + 2.0 * f32::EPSILON
        } else {
            f32::from_bits(orig.to_bits() + 5)
        };
        for bad in [wrong, f32::NAN, f32::INFINITY] {
            dst[p..p + 4].copy_from_slice(&bad.to_le_bytes());
            assert!(check(&dst).is_err());
        }
        dst[p..p + 4].copy_from_slice(&orig.to_le_bytes());
    }
}
