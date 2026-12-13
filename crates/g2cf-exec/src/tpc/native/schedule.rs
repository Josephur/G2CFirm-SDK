// SPDX-License-Identifier: MIT OR Apache-2.0
//! Static list scheduling for one independent group of rows. Values never
//! cross a back edge. Each time step is one issue bundle even when packed.
use super::*;

impl Pointwise {
    pub(super) fn ops(self) -> &'static [Alu] {
        use Alu::*;
        match self {
            Self::Bf16Copy => &[],
            Self::Bf16Add => &[AddBf16(Vrf(0))],
            Self::Bf16AddMul => &[AddBf16(Vrf(1)), MulBf16],
            Self::U32XorAdd => &[Xor32, Add32],
        }
    }

    pub(super) fn constants(self) -> u8 {
        match self {
            Self::Bf16Add => 1,
            Self::Bf16AddMul => 2,
            _ => 0,
        }
    }
}

fn slot(body: &mut Vec<Bundle>, at: usize) -> &mut Bundle {
    if at >= body.len() {
        body.resize(at + 1, Bundle::default());
    }
    &mut body[at]
}

// KERNEL_CONFIG.IRF_32BIT_COMPATIBILITY is the only MMIO change.
// Use the qualified lookup prologue for H6. It omits LU invalidation.
pub(super) fn entry(start: u8, h6: bool) -> Vec<Bundle> {
    let mut setup = vec![Bundle::default(); 18];
    setup[0].load = Some(Load::Event);
    setup[1].store = Some(Store::Invalidate);
    setup[2].load = Some(Load::Config(start));
    setup[6].scalar = Some(Scalar::Compatibility(start));
    setup[13].store = Some(Store::Config(start));
    if h6 {
        setup.remove(1);
    }
    setup
}

pub(super) fn lower(plan: Plan) -> Result<Code> {
    if !matches!(plan.unroll, 1 | 2 | 4 | 8) {
        return Err(Error::Length);
    }
    let n = usize::from(plan.unroll);
    let start = plan.kernel.ops().len() as u8;
    let constants = plan.kernel.constants();
    let mut setup = entry(start, false);

    // I0 is the box origin and I1 its size. I3 is free for reuse only
    // after extracting the exclusive end. Broadcast BF16 scalars once.
    let end = if constants == 2 { 3 } else { 2 };
    let mut args = vec![Bundle::default(); (end + 4).max(end + n + 1)];
    args[0].load = Some(Load::Clear(Row(0)));
    args[0].scalar = Some(Scalar::End);
    if constants > 0 {
        args[0].vector = Some(Vector::Splat(constants - 1));
    }
    if constants == 2 {
        args[2].load = Some(Load::Bias);
    }
    args[1].scalar = Some(Scalar::ReadStart(start));
    args[end].scalar = Some(Scalar::ReadEnd(start + 1));
    for i in 1..n {
        args[end + i].load = Some(Load::Clear(Row(i as u8)));
    }
    setup.extend(args);

    let mut body = Vec::new();
    let mut free_at = [0; 8];
    for i in 0..n {
        let r = Row(i as u8);
        // Coordinate calculation for the next row can overlap a load,
        // vector arithmetic and the store for three other rows.
        if i == 0 {
            slot(&mut body, 0).load = Some(Load::Counter);
        } else {
            // Preserve the qualified SET_INDX + LD_TNSR pair at the
            // start of every loop. New coordinates read I2 only after
            // its first tensor use, never on the same issue.
            slot(&mut body, i + 1).scalar = Some(Scalar::Coordinate(r));
        }
        let load = if i == 0 { 1 } else { i + 2 };
        let reg = free_at
            .iter()
            .position(|&at| at <= load)
            .ok_or(Error::Job)?;
        let v = Vrf(constants + reg as u8);
        slot(&mut body, load).load = Some(Load::Tensor(r, v));
        let mut ready = load + 4;
        // Gaudi 2 can forward an unmodified load directly to ST_TNSR.
        let mut store = load + 1;
        for &op in plan.kernel.ops() {
            while slot(&mut body, ready).vector.is_some() {
                ready += 1;
            }
            slot(&mut body, ready).vector = Some(Vector::Apply(op, v));
            // Gaudi 2 forwards the vector result to ST_TNSR on the
            // following issue. A dependent ALU operation needs four.
            store = ready + 1;
            ready += 4;
        }
        while slot(&mut body, store).store.is_some() {
            store += 1;
        }
        slot(&mut body, store).store = Some(Store::Tensor(r, v));
        free_at[reg] = store + 1;
    }
    // Leave at least six issues in a short copy loop.
    body.resize(body.len().max(6), Bundle::default());
    Ok(Code {
        setup,
        start,
        step: plan.unroll,
        body,
    })
}
