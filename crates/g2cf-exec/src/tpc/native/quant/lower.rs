// SPDX-License-Identifier: MIT OR Apache-2.0
//! Static VRF allocation for complete, disjoint row groups. Channel vectors
//! and dot weights are immutable across all loop iterations in the box.
use super::{
    super::bf16::{
        isa::{
            Inst::{self, *},
            Math::*,
            Pack, Unpack,
        },
        lower::{Code, butterfly, masks, range},
        schedule::Schedule,
    },
    *,
};

pub(super) fn build(plan: Plan) -> Result<Code> {
    plan.check()?;
    let mut setup = Schedule::new();
    let mut body = Schedule::new();
    match plan.kernel {
        Dot => {
            masks(&mut setup, 16);
            broadcast(&mut setup, 1, 24, plan.lanes / 128, 128, false);
            dot(&mut body, plan);
        }
        op if op.unpack() => {
            for lane in 0..4 {
                setup.alu(36 + lane, ScaleLane(lane));
            }
            unpack(&mut body, plan);
        }
        op => {
            let scale_step = if matches!(op, F32Quant | F32ResidualQuant) {
                64
            } else {
                128
            };
            let count = plan.lanes / scale_step;
            let bias_len = if op.broadcast(2) { plan.lanes / 128 } else { 0 };
            let base = if plan.is_wide() && op.broadcast(1) {
                40 - (count + bias_len) as u8
            } else {
                36
            };
            if op.broadcast(1) {
                broadcast(&mut setup, 1, base, count, scale_step, op == F32CastScale);
            }
            if op.broadcast(2) {
                broadcast(&mut setup, 2, base + count as u8, bias_len, 128, false);
            }
            channels(&mut body, plan, base, scale_step);
        }
    }
    // LOOP and its delay issue add two more cycles before the first row.
    setup.slots.extend([[None; 4]; 2]);
    Ok(Code {
        range: range(0, false, plan.unroll),
        constants: setup.slots,
        body: body.slots,
    })
}

// The range prologue cleared all axes of I2. Restore its column before
// starting the loop, whose counter writes only the second dimension.
fn broadcast(s: &mut Schedule, slot: u8, dst: u8, vectors: u32, step: u32, unpack: bool) {
    for i in 0..vectors {
        if i > 0 {
            s.push(Column(0, i * step));
        }
        s.push(if unpack {
            LoadUnpack(0, slot, dst + i as u8, Unpack::Half)
        } else {
            Load(0, slot, dst + i as u8)
        });
    }
    if vectors > 1 {
        s.push(Column(0, 0));
    }
}

fn begin(s: &mut Schedule, n: u8, load: Inst) {
    s.begin_load(load);
    for r in 1..n {
        s.push(Offset(r));
    }
}

fn channels(s: &mut Schedule, plan: Plan, base: u8, scale_step: u32) {
    let op = plan.kernel;
    let n = plan.unroll;
    let fp8 = matches!(op, Fp8Cast | Fp8Scale | Fp8ScaleAdd | Fp8ScaleBias);
    let cast = matches!(op, F32Cast | F32CastScale);
    let f32 = matches!(op, F32Quant | F32ResidualQuant);
    let output = plan.operands().len() as u8 - 1;
    let load = |r, d| {
        if fp8 {
            LoadUnpack(r, 0, d, Unpack::Byte)
        } else {
            Load(r, 0, d)
        }
    };
    begin(s, n, load(0, 0));
    // V0..4*n hold row quads and the following four registers may
    // hold residual temporaries. A wide scale (and any bias) occupies
    // the high registers. Iterate through contiguous 256-channel slices
    // without changing the logical row or repeating the first scale.
    let temporary = if plan.is_wide() { 4 * n } else { 32 };
    for start in (0..plan.lanes).step_by(256) {
        let scale = base + (start / scale_step) as u8;
        let bias = scale + (plan.lanes / 128) as u8;
        for col in 0..if f32 || cast {
            4
        } else if fp8 {
            1
        } else {
            2
        } {
            for r in 0..n {
                let d = r * 4 + col;
                if col > 0 || start > 0 {
                    s.push(Column(
                        r,
                        start + u32::from(col) * if f32 || cast { 64 } else { 128 },
                    ));
                }
                if col != 0 || r != 0 || start != 0 {
                    s.push(load(r, d));
                }
                if fp8 {
                    s.alu(d, FromFp8(d));
                } else if cast {
                    if col % 2 == 1 {
                        s.alu(d - 1, Narrow(d - 1));
                        if op == F32CastScale {
                            s.alu(d - 1, Mul16(d - 1, scale + col / 2));
                        }
                    }
                } else {
                    let tmp = temporary + r % 4;
                    if matches!(op, Bf16ResidualQuant | F32ResidualQuant) {
                        s.push(Load(r, 2, tmp));
                        s.alu(d, if f32 { Add(d, tmp) } else { Add16(d, tmp) });
                    }
                    s.alu(
                        d,
                        if f32 {
                            Mul(d, scale + col)
                        } else {
                            Mul16(d, scale + col)
                        },
                    );
                    if op == Bf16ScaleAdd {
                        s.push(Load(r, 2, tmp));
                        s.alu(d, Add16(d, tmp));
                    } else if op == Bf16ScaleBias {
                        s.alu(d, Add16(d, bias + col));
                    }
                }
            }
        }
        for r in 0..n {
            let d = r * 4;
            if !fp8 {
                s.push(Column(r, start));
            }
            if matches!(
                op,
                Bf16Quant | Bf16ResidualQuant | F32Quant | F32ResidualQuant
            ) {
                let pack = if f32 {
                    Pack::WordToByte
                } else {
                    Pack::HalfToByte
                };
                s.alu(d, if f32 { ClipF32(d) } else { ClipBf16(d) });
                s.push(StorePack(r, output, d, pack));
                if start != 0 {
                    s.push(Column(r, 0));
                }
                continue;
            }
            for i in 0..2 {
                if i > 0 {
                    s.push(Column(r, start + 128));
                }
                let v = d + i;
                if fp8 && op != Fp8Cast {
                    s.alu(v, Mul16(v, scale + i));
                    if op == Fp8ScaleAdd {
                        let tmp = temporary + (2 * r + i) % 4;
                        s.push(Load(r, 2, tmp));
                        s.alu(v, Add16(v, tmp));
                    } else if op == Fp8ScaleBias {
                        s.alu(v, Add16(v, bias + i));
                    }
                }
                if cast {
                    s.push(StorePack(r, output, d + 2 * i, Pack::WordToHalf));
                } else {
                    s.push(Store(r, output, v));
                }
            }
            s.push(Column(r, 0));
        }
    }
}

fn unpack(s: &mut Schedule, plan: Plan) {
    let signed = matches!(plan.kernel, I4Bf16 | I4Fp8);
    let fp8 = matches!(plan.kernel, I4Fp8 | U4Fp8);
    let load = |r, d| LoadUnpack(r, 0, d, Unpack::Nibble);
    begin(s, plan.unroll, load(0, 0));
    // Up to three rows in flight. LD_TNSR's 4-to-8 permutation cancels
    // CONVERT's even/odd nibble split, so each byte vector has 256
    // consecutive weights in the caller's original order.
    for r in 0..plan.unroll {
        let x = 12 * (r % 3);
        if r != 0 {
            s.push(load(r, x));
        }
        let g = x + 2;
        s.push(Load(r, 1, g));
        s.alu(
            x,
            if signed {
                SignedNibbles(x)
            } else {
                UnsignedNibbles(x)
            },
        );
        s.alu(g, DualGroup(g, 0));
        for lane in 0..4 {
            let scale = x + 8 + lane;
            s.push(Move(scale, g));
            s.alu(scale, Shuffle16(scale, 36 + lane));
        }
        for half in 0..2 {
            // Expand the two 32-byte source groups in each dual group.
            // Select groups 0,1 or 2,3 and replace the odd destinations
            // with the other half. Only even bytes enter CONVERT.
            let hi = x + half;
            let lo = x + 3;
            s.push(Move(lo, hi));
            s.alu(lo, ExpandGroup(lo, 0));
            s.alu(hi, ExpandGroup(hi, 1));
            for (i, perm) in [(0, 0x50), (1, 0xfa)] {
                let lane = 2 * half + i;
                let v = x + 4 + lane;
                s.alu(v, DualGroup(lo, perm));
                s.alu(v, MergeOdd(hi, perm));
                // The unsigned path also fits the signed byte conversion
                // exactly since every expanded value is in 0..=15.
                s.alu(v, ByteToBf16(v));
                s.alu(v, Mul16(v, x + 8 + lane));
            }
        }
        for i in 0..if fp8 { 2 } else { 4 } {
            if i > 0 {
                s.push(Column(r, u32::from(i) * if fp8 { 256 } else { 128 }));
            }
            if fp8 {
                let v = x + 4 + i * 2;
                s.alu(v, ClipBf16(v));
                s.push(StorePack(r, 2, v, Pack::HalfToByte));
            } else {
                s.push(Store(r, 2, x + 4 + i));
            }
        }
        s.push(Column(r, 0));
    }
}

fn dot(s: &mut Schedule, plan: Plan) {
    let n = plan.unroll;
    let cols = plan.lanes / 128;
    begin(s, n, Load(0, 0, 20));
    for r in 0..n {
        s.alu(2 * r, Zero);
        s.push(Clear(2 * r + 1));
    }
    for col in 0..cols {
        for r in 0..n {
            let x = 20 + (col as u8 * n + r) % 4;
            if col > 0 {
                s.push(Column(r, col * 128));
            }
            if r != 0 || col != 0 {
                s.push(Load(r, 0, x));
            }
            s.alu(2 * r, DotAcc16(x, 24 + col as u8));
        }
    }
    // Pair the even and odd accumulation chains before the six-stage
    // FP32 butterfly. No horizontal reassociation across K chunks.
    butterfly(s, n, 16);
    for r in 0..n {
        if cols > 1 {
            s.push(Column(r, 0));
        }
        s.push(Store(r, 2, 2 * r));
    }
}
