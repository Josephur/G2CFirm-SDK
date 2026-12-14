// SPDX-License-Identifier: MIT OR Apache-2.0
//! Audit decoded control flow, register use, channel permutations and
//! coverage against the tensor contract, independently of the lowering.
use super::{
    super::bf16::{
        isa::{Bundle, Inst::*, Pack, Unpack},
        lower::Code,
        verify::check_loop,
    },
    *,
};
use std::collections::BTreeSet;

pub(super) fn check(plan: Plan, code: &Code, text: &[u8]) -> Result<Report> {
    let fixed = match plan.kernel {
        Dot => (7 << 16) | (((1 << (plan.lanes / 128)) - 1) << 24),
        F32Cast | Fp8Cast => 0,
        op if plan.is_wide() => {
            let step = if matches!(
                op,
                F32Quant | F32ResidualQuant | Fp8ScaleBias | Bf16ScaleBias
            ) {
                64
            } else {
                128
            };
            let n = plan.lanes / step;
            ((1u64 << n) - 1) << (40 - n)
        }
        F32Quant | F32ResidualQuant | Fp8ScaleBias | Bf16ScaleBias | I4Bf16 | U4Bf16 | I4Fp8
        | U4Fp8 => 15 << 36,
        _ => 3 << 36,
    };
    check_loop(code, text, 0, plan.unroll, fixed, |setup, body| {
        let mut values = flow::Flow::new(plan);
        coverage(plan, setup, true, &mut values)?;
        coverage(plan, body, false, &mut values)?;
        values.finish()
    })
}

fn coverage(plan: Plan, slots: &[Bundle], setup: bool, values: &mut flow::Flow) -> Result<()> {
    let mut missing = BTreeSet::new();
    let op = plan.kernel;
    for (i, &operand) in plan.operands().iter().enumerate() {
        if op.broadcast(i) != setup {
            continue;
        }
        let [cols, height] = plan.shape(i, u32::from(plan.unroll))?;
        let step = (256 / operand.element().bytes()) as usize;
        for row in 0..height {
            for col in (0..cols).step_by(step) {
                missing.insert((operand.writes(), i as u8, row as u8, col));
            }
        }
    }
    let read_mode = |slot| match (op, slot) {
        (Fp8Cast | Fp8Scale | Fp8ScaleAdd | Fp8ScaleBias, 0) => Some(Unpack::Byte),
        (I4Bf16 | U4Bf16 | I4Fp8 | U4Fp8, 0) => Some(Unpack::Nibble),
        (F32CastScale, 1) => Some(Unpack::Half),
        _ => None,
    };
    let write_mode = match op {
        Bf16Quant | Bf16ResidualQuant | I4Fp8 | U4Fp8 => Some(Pack::HalfToByte),
        F32Quant | F32ResidualQuant => Some(Pack::WordToByte),
        F32Cast | F32CastScale => Some(Pack::WordToHalf),
        _ => None,
    };
    let mut coord = [None; 8];
    let mut changes = [0usize; 8];
    if setup {
        coord[0] = Some((0, 0));
    }
    for &inst in slots.iter().flatten().flatten() {
        let (write, i, slot) = match inst {
            Counter(0) if !setup && coord[0].is_none() => {
                coord[0] = Some((0, 0));
                continue;
            }
            Offset(i)
                if !setup
                    && i < plan.unroll
                    && coord[0] == Some((0, 0))
                    && coord[i as usize].is_none() =>
            {
                coord[i as usize] = Some((i, 0));
                continue;
            }
            Column(i, col) => {
                let x = &mut coord[i as usize].as_mut().ok_or(Error::Job)?.1;
                if col >= plan.lanes || *x == col {
                    return Err(Error::Job);
                }
                *x = col;
                changes[i as usize] += 1;
                continue;
            }
            Load(i, t, _) if read_mode(t).is_none() => (false, i, t),
            LoadUnpack(i, t, _, mode) if read_mode(t) == Some(mode) => (false, i, t),
            Store(i, t, _) if write_mode.is_none() => (true, i, t),
            StorePack(i, t, _, mode) if write_mode == Some(mode) => (true, i, t),
            Alu(..) | Clear(_) | Move(..) => {
                values.compute(inst)?;
                continue;
            }
            _ => return Err(Error::Job),
        };
        let (row, col) = coord[i as usize].ok_or(Error::Job)?;
        if !missing.remove(&(write, slot, row, col)) {
            return Err(Error::Job);
        }
        values.memory(inst, row, col)?;
    }
    // Every loop row traverses the same slices. A reset issued to the
    // wrong row can be hidden by a later column update before the load.
    if !missing.is_empty()
        || coord.iter().flatten().any(|&(_, col)| col != 0)
        || (!setup
            && changes[..plan.unroll as usize]
                .iter()
                .any(|&n| n != changes[0]))
    {
        return Err(Error::Job);
    }
    Ok(())
}
