// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independently partition the decoded eight-row activation into input,
//! arithmetic and store phases. Reject any issue crossing a phase boundary.
use super::{
    Error, Result,
    isa::{Bundle, Inst::*, Math::*, Table},
};

pub(in crate::tpc::native) fn take<'a>(
    remaining: &mut &'a [Bundle],
    operations: usize,
) -> Result<&'a [Bundle]> {
    let mut count = 0;
    for (i, slot) in remaining.iter().enumerate() {
        count += slot.iter().flatten().count();
        if count >= operations {
            let (phase, tail) = remaining.split_at(i + 1);
            if count != operations || !tail.starts_with(&[[None; 4]; 6]) {
                return Err(Error::Job);
            }
            *remaining = &tail[6..];
            return Ok(phase);
        }
    }
    Err(Error::Job)
}

pub(super) fn check(setup: &[Bundle], mut body: &[Bundle], gated: bool) -> Result<()> {
    if !setup.iter().flatten().flatten().copied().eq([
        Alu(32, PosInf),
        Alu(33, NegInf),
        Alu(34, Zero),
        Alu(39, Half),
    ]) {
        return Err(Error::Job);
    }
    let reads = take(&mut body, if gated { 24 } else { 16 })?;
    let mut initialized = [false; 8];
    let mut missing = [[true, gated]; 8];
    for bundle in reads {
        // An offset or load must see coordinates from a previous issue.
        let ready = initialized;
        for &op in bundle.iter().flatten() {
            match op {
                Counter(0) if !initialized[0] => initialized[0] = true,
                Offset(r @ 1..=7) if ready[0] && !initialized[r as usize] => {
                    initialized[r as usize] = true;
                }
                Load(r @ 0..=7, slot @ 0..=1, v) if ready[r as usize] && v == r + slot * 8 => {
                    if !std::mem::take(&mut missing[r as usize][slot as usize]) {
                        return Err(Error::Job);
                    }
                }
                _ => return Err(Error::Job),
            }
        }
    }
    if missing.into_iter().flatten().any(|v| v) {
        return Err(Error::Job);
    }
    for base in [0, 4] {
        check_rows(take(&mut body, 100)?, base, 4)?;
    }
    if gated
        && !take(&mut body, 8)?
            .iter()
            .flatten()
            .flatten()
            .copied()
            .eq((0..8).map(|r| Alu(r, Mul16(r, r + 8))))
    {
        return Err(Error::Job);
    }
    if !body
        .iter()
        .flatten()
        .flatten()
        .copied()
        .eq((0..8).map(|r| Store(r, if gated { 2 } else { 1 }, r)))
    {
        return Err(Error::Job);
    }
    Ok(())
}

// Track the expression and original row held in each VRF. No intermediate
// from the first four rows can satisfy the second group's dependencies.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Value {
    Unknown,
    X,
    Z,
    Seed,
    Accumulator,
    ExponentFloor,
    Remainder,
    HighPart,
    Reduced,
    Shift,
    ExpIndex,
    Cleared,
    ExpCoefficient,
    Integer,
    Power,
    Scaled,
    Low,
    High,
    Classified,
    Exponential,
    Denominator,
    Fraction,
    ReciprocalCoefficient,
    Estimate,
    Inverse,
    Product,
}

pub(in crate::tpc::native) fn check_rows(group: &[Bundle], base: u8, count: u8) -> Result<()> {
    use Value::*;
    let mut value = [(Unknown, 0u8); 40];
    for row in base..base + count {
        value[row as usize] = (X, row);
    }
    for &op in group.iter().flatten().flatten() {
        let row = |i: u8, kind| {
            let (actual, r) = value[i as usize];
            if actual == kind {
                Ok(r)
            } else {
                Err(Error::Job)
            }
        };
        let pair = |a, x, b, y| {
            let r = row(a, x)?;
            if row(b, y)? == r {
                Ok(r)
            } else {
                Err(Error::Job)
            }
        };
        let (dest, kind, r) = match op {
            Move(d, 39) => (d, Seed, 0),
            Move(d, a) => (d, Remainder, row(a, Z)?),
            Clear(d) => (d, Cleared, 0),
            Lookup(Table::Exp, a, d) if value[d as usize].0 == Cleared => {
                (d, ExpCoefficient, row(a, ExpIndex)?)
            }
            Lookup(Table::Recip, a, d) if value[d as usize].0 == Cleared => {
                (d, ReciprocalCoefficient, row(a, Fraction)?)
            }
            Alu(d, f) => {
                let (kind, r) = match f {
                    Neg(a) => (Z, row(a, X)?),
                    Mac16(a, 0x3fb9) if value[d as usize].0 == Seed => (Accumulator, row(a, Z)?),
                    Floor(a) => (ExponentFloor, row(a, Accumulator)?),
                    Mac16(a, 0xbf30) => (HighPart, pair(a, ExponentFloor, d, Remainder)?),
                    Mac16(a, 0xbbb9) => (Reduced, pair(a, ExponentFloor, d, HighPart)?),
                    Shifted(a) => (Shift, row(a, Reduced)?),
                    Index(a) => (ExpIndex, row(a, Shift)?),
                    Int16(a) => (Integer, row(a, ExponentFloor)?),
                    Exponent(a) => (Power, row(a, Integer)?),
                    Scale(a, b) => (Scaled, pair(a, Power, b, ExpCoefficient)?),
                    LowClamp(a, 33) => (Low, row(a, Z)?),
                    HighClamp(a, 32) => (High, row(a, Low)?),
                    Class16(a) => (Classified, row(a, High)?),
                    Exp(a) => (Exponential, pair(a, Classified, d, Scaled)?),
                    AddOne16(a) => (Denominator, row(a, Exponential)?),
                    Mantissa(a) => (Fraction, row(a, Denominator)?),
                    Reciprocal(a, b) => (Estimate, pair(a, Denominator, b, ReciprocalCoefficient)?),
                    Underflow(a, 34) => (Inverse, pair(a, Denominator, d, Estimate)?),
                    Mul16(a, b) => (Product, pair(a, X, b, Inverse)?),
                    _ => return Err(Error::Job),
                };
                (d, kind, r)
            }
            _ => return Err(Error::Job),
        };
        if (kind == Product && dest != r) || (kind != Product && !matches!(dest, 16..=31 | 35..=38))
        {
            return Err(Error::Job);
        }
        value[dest as usize] = (kind, r);
    }
    if (base..base + count).any(|r| value[r as usize] != (Product, r)) {
        return Err(Error::Job);
    }
    Ok(())
}
