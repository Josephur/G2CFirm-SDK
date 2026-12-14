// SPDX-License-Identifier: MIT OR Apache-2.0
//! Scalar numerical contracts. The routines here do not inspect instructions
//! or depend on the TPC lowering. All raw inputs and outputs are little endian.
use super::*;
use crate::{golden::bf16, tpc::Element};

/// Gaudi 2 E4M3, bias 7, round to nearest even with CLIP_FP. Both signs
/// of infinity saturate. The canonical NaN is positive with all fraction
/// bits set. There is no finite extension of the all-ones exponent.
pub fn fp8_143(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7f;
    }
    let sign = ((x.to_bits() >> 24) as u8) & 0x80;
    let mag = x.abs();
    let code = if mag >= 240.0 {
        0x77
    } else if mag < 1.0 / 64.0 {
        // The subnormal step is 2^-9, including the transition to 0x08.
        (mag * 512.0).round_ties_even() as u8
    } else {
        let v = mag.to_bits();
        let rounded = (v + 0x7_ffff + ((v >> 20) & 1)) >> 20;
        (rounded - (127 - 7) * 8) as u8
    };
    sign | code
}

/// Decode every FP8-143 bit pattern to its exact FP32 value. NaNs use
/// the canonical TPC FP32 payload.
pub fn decode_fp8_143(x: u8) -> f32 {
    let exp = (x >> 3) & 15;
    let frac = x & 7;
    let sign = u32::from(x >> 7) << 31;
    let mag = match exp {
        0 => (f32::from(frac) / 512.0).to_bits(),
        15 if frac == 0 => f32::INFINITY.to_bits(),
        15 => return f32::from_bits(0x7fff_ffff),
        _ => (u32::from(exp + 120) << 23) | (u32::from(frac) << 20),
    };
    f32::from_bits(mag | sign)
}

fn narrow(x: f32) -> u16 {
    if x.is_nan() { 0x7fff } else { bf16(x) }
}

fn widen(x: u16) -> f32 {
    f32::from_bits(u32::from(x) << 16)
}

// Default arithmetic flushes denormal inputs and results while CONVERT
// preserves signed zero and representable denormals. MUL adds positive
// zero, so an exact zero product is positive, even with a negative input.
fn flush(x: f32) -> f32 {
    if x.is_subnormal() {
        0.0_f32.copysign(x)
    } else {
        x
    }
}

fn add(x: f32, y: f32) -> f32 {
    flush(flush(x) + flush(y))
}

fn mac(x: f32, y: f32, acc: f32) -> f32 {
    flush(flush(x).mul_add(flush(y), flush(acc)))
}

// MUL.BF16 rounds to the BF16 destination before flushing denormal
// results. At the midpoint below the least normal the even result is
// 0x0080. Flushing the wider FP32 intermediate first loses that carry.
fn mul16(x: f32, y: f32) -> f32 {
    flush(widen(narrow(flush(x).mul_add(flush(y), 0.0))))
}

fn bf(src: &[u8], i: usize) -> f32 {
    widen(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]))
}

fn fp(src: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(src[4 * i..4 * i + 4].try_into().unwrap())
}

fn dot(a: &[u8], b: &[u8]) -> u32 {
    let mut acc = [0.0; 128];
    for i in 0..a.len() / 2 {
        acc[i % 128] = mac(bf(a, i), bf(b, i), acc[i % 128]);
    }
    // First pair adjacent lanes, then combine peer groups in this order.
    // Each stage computes both copies, as it would in a vector butterfly.
    for bit in [0, 5, 6, 4, 1, 2, 3] {
        for i in 0..128 {
            let j = i ^ (1 << bit);
            if i < j {
                acc[i] = add(acc[i], acc[j]);
                acc[j] = acc[i];
            }
        }
    }
    if acc[0].is_nan() {
        0x7fff_ffff
    } else {
        acc[0].to_bits()
    }
}

/// Return the IEEE FP32 bits for a single BF16 vector dot product.
/// The compact and replicated bindings use the same reduction tree.
pub fn dot_scalar(plan: Plan, x: &[u8], weights: &[u8]) -> Result<u32> {
    plan.check()?;
    if plan.kernel != Dot || x.len() != 2 * plan.lanes as usize || weights.len() != x.len() {
        return Err(Error::Length);
    }
    Ok(dot(x, weights))
}

/// Evaluate one logical row. Pass exactly the active bytes of each input
/// in slot order, excluding padding. A broadcast scale, bias or dot vector
/// uses the same bytes for every invocation.
pub fn row(plan: Plan, inputs: &[&[u8]], output: &mut [u8]) -> Result<()> {
    plan.check()?;
    let operands = plan.operands();
    if inputs.len() + 1 != operands.len() {
        return Err(Error::Length);
    }
    for (i, op) in operands.iter().enumerate() {
        let bytes = inputs.get(i).map_or(output.len(), |v| v.len());
        if bytes as u64 != u64::from(plan.shape(i, 1)?[0]) * op.element().bytes() {
            return Err(Error::Length);
        }
    }
    let op = plan.kernel;
    let a = inputs[0];
    if op == Dot {
        let bits = dot(a, inputs[1]).to_le_bytes();
        for dst in output.chunks_exact_mut(4) {
            dst.copy_from_slice(&bits);
        }
        return Ok(());
    }
    let fp8 = operands[inputs.len()].element() == Element::Fp8_143;
    for i in 0..plan.lanes as usize {
        let v = match op {
            F32Quant | F32ResidualQuant => {
                let mut x = fp(a, i);
                if op == F32ResidualQuant {
                    x = add(x, fp(inputs[2], i));
                }
                mac(x, fp(inputs[1], i), 0.0)
            }
            I4Bf16 | U4Bf16 | I4Fp8 | U4Fp8 => {
                let nibble = (a[i / 2] >> (4 * (i % 2))) & 15;
                let q = if matches!(op, I4Bf16 | I4Fp8) && nibble >= 8 {
                    f32::from(nibble) - 16.0
                } else {
                    f32::from(nibble)
                };
                mul16(q, bf(inputs[1], i / 128))
            }
            _ => {
                let mut x = match operands[0].element() {
                    Element::Bf16 => bf(a, i),
                    Element::F32 => widen(narrow(fp(a, i))),
                    Element::Fp8_143 => decode_fp8_143(a[i]),
                    _ => return Err(Error::Job),
                };
                if op == Bf16ResidualQuant {
                    x = widen(narrow(add(x, bf(inputs[2], i))));
                }
                if !matches!(op, Fp8Cast | F32Cast) {
                    x = mul16(x, bf(inputs[1], i));
                }
                if matches!(
                    op,
                    Bf16ScaleAdd | Bf16ScaleBias | Fp8ScaleAdd | Fp8ScaleBias
                ) {
                    x = add(x, bf(inputs[2], i));
                }
                x
            }
        };
        if fp8 {
            output[i] = fp8_143(v);
        } else {
            output[2 * i..2 * i + 2].copy_from_slice(&narrow(v).to_le_bytes());
        }
    }
    Ok(())
}

#[test]
fn multiply_rounds_to_bf16_before_flushing_denormal_results() {
    // Independently checked simulator products. The first result is
    // exactly halfway between 0x007f and 0x0080, the third is below it.
    for (x, y, expected) in [
        (0x3d40, 0x02aa, 0x0080),
        (0xbd50, 0x029d, 0x8080),
        (0x3d40, 0x02a9, 0x0000),
        (0xbd40, 0x02a9, 0x8000),
        (0x007f, 0x4000, 0x0000),
    ] {
        assert_eq!(narrow(mul16(widen(x), widen(y))), expected);
    }
}
