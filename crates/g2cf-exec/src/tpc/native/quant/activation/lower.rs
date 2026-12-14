// SPDX-License-Identifier: MIT OR Apache-2.0
use super::{
    Plan, Result,
    bf16::{
        isa::{Inst::*, Math::*},
        lower::{Code, range, scaled_group},
        schedule::Schedule,
    },
};

pub(super) fn build(plan: Plan) -> Result<Code> {
    plan.check()?;
    let n = plan.unroll;
    let vectors = plan.vectors();
    let mut setup = Schedule::new();
    setup.alu(32, PosInf);
    setup.alu(33, NegInf);
    setup.alu(34, Zero);
    setup.alu(39, Half);
    // The prologue cleared I2. Only its column moves within this setup.
    setup.push(Load(0, 1, 28));
    if plan.lanes == 256 {
        setup.push(Column(0, 128));
        setup.push(Load(0, 1, 29));
        setup.push(Column(0, 0));
    }
    setup.slots.extend([[None; 4]; 2]);

    // Keep V0..V7 for the inputs/results and V8..V15 for the gates.
    // Both halves of the same row share a coordinate register. Restore
    // its column to zero before the next phase or the next iteration.
    let mut body = Schedule::new();
    body.begin(0);
    for r in 1..n {
        body.push(Offset(r));
    }
    for x in 0..vectors {
        let r = x % n;
        if x >= n {
            body.push(Column(r, 128));
        }
        if x != 0 {
            body.push(Load(r, 0, x));
        }
        if plan.gated {
            body.push(Load(r, 2, 8 + x));
        }
        if x >= n {
            body.push(Column(r, 0));
        }
    }
    body.finish_phase();
    for x in 0..vectors {
        body.alu(x, Mul16(x, 28 + x / n));
    }
    for base in (0..vectors).step_by(4) {
        body.finish_phase();
        scaled_group(&mut body, base, (vectors - base).min(4));
    }
    if plan.gated {
        body.finish_phase();
        for x in 0..vectors {
            body.alu(x, Mul16(x, 8 + x));
        }
    }
    body.finish_phase();
    for x in 0..vectors {
        let r = x % n;
        if x >= n {
            body.push(Column(r, 128));
        }
        body.push(Store(r, if plan.gated { 3 } else { 2 }, x));
        if x >= n {
            body.push(Column(r, 0));
        }
    }
    Ok(Code {
        range: range(0, true, n),
        constants: setup.slots,
        body: body.slots,
    })
}
