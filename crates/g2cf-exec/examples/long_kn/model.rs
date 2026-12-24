// SPDX-License-Identifier: MIT OR Apache-2.0
//! Host model of one full-K BF16 reduction, and its operands.

pub fn mix(mut v: u32) -> u32 {
    v = v.wrapping_add(0x9e37_79b9);
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^ (v >> 16)
}

pub fn noise(bytes: usize, seed: u32) -> Vec<u8> {
    let seed = mix(seed);
    let words = (0..bytes.div_ceil(4)).flat_map(|i| mix(i as u32 ^ seed).to_le_bytes());
    words.take(bytes).collect()
}

/// Finite nonzero BF16 values with every fraction bit in use and exponents
/// from 2^-5 to 2^4, so that a sum depends on the order of its terms.
pub fn operand(len: usize, seed: u32) -> Vec<u16> {
    let seed = mix(seed);
    let value = |v: u32| ((v & 0x807f) | ((122 + (v >> 16) % 10) << 7)) as u16;
    (0..len).map(|i| value(mix(i as u32 ^ seed))).collect()
}

pub fn bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn wide(v: u16) -> f32 {
    f32::from_bits(u32::from(v) << 16)
}

/// `rows` × N sums. Each step adds eight products in ascending K to the
/// FP32 accumulator and rounds once, to the nearest even value.
///
/// Products of [operand] values are multiples of 2^-24 and a sum of 32,768
/// of them stays below 2^25, so the FP64 step is exact.
pub fn sums(a: &[u16], b: &[u16], k: usize, n: usize) -> Vec<f32> {
    assert!(a.len().is_multiple_of(k) && b.len() == k * n && k.is_multiple_of(8));
    let rows = a.len() / k;
    let b: Vec<f64> = b.iter().map(|&v| wide(v).into()).collect();
    let mut out = vec![0f32; rows * n];
    let threads = std::thread::available_parallelism().map_or(1, |v| v.get());
    let part = rows.div_ceil(threads);
    std::thread::scope(|s| {
        for (out, a) in out.chunks_mut(part * n).zip(a.chunks(part * k)) {
            let b = &b;
            s.spawn(move || {
                // Stay in the cache by finishing 128 positions of all rows.
                for first in (0..k).step_by(128) {
                    for (out, a) in out.chunks_mut(n).zip(a.chunks(k)) {
                        for at in (first..k.min(first + 128)).step_by(8) {
                            step(out, &a[at..at + 8], &b[at * n..(at + 8) * n]);
                        }
                    }
                }
            });
        }
    });
    out
}

fn step(out: &mut [f32], a: &[u16], b: &[f64]) {
    if a.iter().all(|v| v & 0x7fff == 0) {
        return;
    }
    let mut sum = [0f64; 256];
    let sum = &mut sum[..out.len()];
    for (&a, b) in a.iter().zip(b.chunks_exact(out.len())) {
        let a = f64::from(wide(a));
        for (sum, b) in sum.iter_mut().zip(b) {
            *sum += a * b;
        }
    }
    for (out, sum) in out.iter_mut().zip(sum) {
        *out = (f64::from(*out) + *sum) as f32;
    }
}
