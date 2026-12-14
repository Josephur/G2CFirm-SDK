// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic IEEE binary32 inputs for the opt-in TX ADD sweep.

pub(super) const LANES: u32 = 32768;

/// Ordered pairs of signed boundary words, followed by wider bit coverage.
/// The second part includes midpoint cases with either low bit in the
/// significand, and operands of opposing signs near cancellation.
pub(super) fn operands(i: u32) -> (u32, u32) {
    const POSITIVE: [u32; 32] = [
        0, 1, 0x00400000, 0x007fffff, 0x00800000, 0x00800001, 0x00ffffff, 0x01000000, 0x017fffff,
        0x01800000, 0x33000000, 0x33800000, 0x33800001, 0x33ffffff, 0x34000000, 0x3e800000,
        0x3effffff, 0x3f000000, 0x3f7fffff, 0x3f800000, 0x3f800001, 0x3ffffffd, 0x40000000,
        0x4b7fffff, 0x7effffff, 0x7f000000, 0x7f7ffffe, 0x7f7fffff, 0x7f800000, 0x7f800001,
        0x7fc00000, 0x7fffffff,
    ];
    let word = |n: u32| POSITIVE[(n & 31) as usize] | ((n & 32) << 26);
    if i < 4096 {
        return (word(i / 64), word(i % 64));
    }
    let mix = |mut x: u32| {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^ (x >> 16)
    };
    let a = mix(2 * i);
    let b = mix(2 * i + 1);
    match i % 4 {
        0 => {
            // Same-sign operand at half of the first operand's ULP.
            let exp = 25 + b % 229;
            (
                (a & 0x807f_ffff) | (exp << 23),
                (a & 0x8000_0000) | ((exp - 24) << 23),
            )
        }
        1 => {
            // Adjacent values of opposite signs, including subnormal results.
            let x = (a & 0x807f_ffff) | ((1 + b % 24) << 23);
            (x, (x + 1) ^ 0x8000_0000)
        }
        _ => (a, b),
    }
}
