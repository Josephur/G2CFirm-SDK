// SPDX-License-Identifier: MIT OR Apache-2.0
//! Follow independently decoded coordinates, expression stages and final
//! stores. Vectors from different rows and channel halves are distinct.
use super::{
    Error, Plan, Report, Result,
    bf16::{
        isa::{Bundle, Inst::*, Math::*},
        lower::Code,
        phased::{check_rows, take},
        verify::check_loop,
    },
};
use std::collections::BTreeSet;

pub(super) fn check(plan: Plan, code: &Code, text: &[u8]) -> Result<Report> {
    let n = plan.unroll;
    let vectors = plan.vectors();
    let scales = if plan.lanes == 128 { 1 } else { 3 };
    let fixed = (7 << 32) | (1 << 39) | (scales << 28);
    check_loop(code, text, 0, n, fixed, |setup, mut body| {
        let mut constants = setup.iter().flatten().flatten().copied();
        if !constants.clone().filter(|op| matches!(op, Alu(..))).eq([
            Alu(32, PosInf),
            Alu(33, NegInf),
            Alu(34, Zero),
            Alu(39, Half),
        ]) {
            return Err(Error::Job);
        }
        let loads = [Load(0, 1, 28), Column(0, 128), Load(0, 1, 29), Column(0, 0)];
        if !constants
            .by_ref()
            .filter(|op| !matches!(op, Alu(..)))
            .eq(loads
                .into_iter()
                .take(if plan.lanes == 128 { 1 } else { 4 }))
        {
            return Err(Error::Job);
        }
        let reads = usize::from(n)
            + usize::from(vectors) * (1 + usize::from(plan.gated))
            + if plan.lanes == 256 {
                usize::from(n) * 2
            } else {
                0
            };
        memory(plan, take(&mut body, reads)?, false)?;
        if !take(&mut body, usize::from(vectors))?
            .iter()
            .flatten()
            .flatten()
            .copied()
            .eq((0..vectors).map(|x| Alu(x, Mul16(x, 28 + x / n))))
        {
            return Err(Error::Job);
        }
        for base in (0..vectors).step_by(4) {
            let count = (vectors - base).min(4);
            check_rows(take(&mut body, 25 * usize::from(count))?, base, count)?;
        }
        if plan.gated
            && !take(&mut body, usize::from(vectors))?
                .iter()
                .flatten()
                .flatten()
                .copied()
                .eq((0..vectors).map(|x| Alu(x, Mul16(x, x + 8))))
        {
            return Err(Error::Job);
        }
        memory(plan, body, true)
    })
}

fn memory(plan: Plan, phase: &[Bundle], storing: bool) -> Result<()> {
    let mut missing = BTreeSet::new();
    for x in 0..plan.vectors() {
        if storing {
            missing.insert((if plan.gated { 3 } else { 2 }, x));
        } else {
            missing.insert((0, x));
            if plan.gated {
                missing.insert((2, x + 8));
            }
        }
    }
    let mut col = [if storing { Some(0) } else { None }; 8];
    let n = plan.unroll;
    for &op in phase.iter().flatten().flatten() {
        match op {
            Counter(0) if !storing && col[0].is_none() => col[0] = Some(0),
            Offset(r)
                if !storing && r > 0 && r < n && col[0] == Some(0) && col[r as usize].is_none() =>
            {
                col[r as usize] = Some(0)
            }
            Column(r, value) if r < n && plan.lanes == 256 => {
                let c = &mut col[r as usize];
                if !matches!((*c, value), (Some(0), 128) | (Some(1), 0)) {
                    return Err(Error::Job);
                }
                *c = Some((value / 128) as u8);
            }
            Load(r, s, v) | Store(r, s, v) if r < n && matches!(op, Store(..)) == storing => {
                let x = r + n * col[r as usize].ok_or(Error::Job)?;
                let gate = !storing && s == 2;
                if v != x + if gate { 8 } else { 0 } || !missing.remove(&(s, v)) {
                    return Err(Error::Job);
                }
            }
            _ => return Err(Error::Job),
        }
    }
    if !missing.is_empty() || col[..usize::from(n)].iter().any(|v| *v != Some(0)) {
        return Err(Error::Job);
    }
    Ok(())
}
