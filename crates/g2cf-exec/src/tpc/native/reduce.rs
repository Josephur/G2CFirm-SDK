// SPDX-License-Identifier: MIT OR Apache-2.0
//! Native Gaudi 2 TPC fixed-order FP32 and BF16 reduction kernels for multi-card
//! collectives (`reduce_scatter` and `all_reduce`).
//!
//! Every kernel sums `inputs` (`2..=8`) dense 256-byte-per-row tensors in
//! strictly fixed slot order `(((s0 + s1) + s2) + ... + s_{N-1})` so results on
//! every card match a single-card sequential reduction bit for bit regardless
//! of network arrival order.
//!
//! Images are generated offline via [`super::compiler::Program`], audited by
//! the inverse VLIW decoder, stale-scalar hazard checker (`KernelSpec::authenticate`),
//! and pinned SHA-384 manifest (`reduce.sha384`), requiring zero H6 LUT state.

use super::{Error, Report, Result, compiler::Program};
use crate::{
    arena::Span,
    kernel::Kernel,
    tpc::{Authenticated, Element, IndexSpace, KernelSpec, Operand, Tensor},
};
use g2cf_proto::crypto::sha384;
use std::fmt::Write as _;

/// Every native reduction row spans one full 256-byte Gaudi 2 vector register
/// (64 FP32 lanes or 128 BF16 lanes).
pub const ROW_BYTES: u64 = 256;

/// Minimum supported shard count for fixed-order multi-shard reduction.
pub const MIN_REDUCE_INPUTS: usize = 2;

/// Maximum supported shard count for fixed-order multi-shard reduction (matches
/// HLS2 2..=8 card scale-up groups).
pub const MAX_REDUCE_INPUTS: usize = 8;

/// Canonical Gaudi 2 TPC FP32 NaN bit pattern (positive, all fraction bits set).
pub const FP32_CANONICAL_NAN: u32 = 0x7fff_ffff;

/// Canonical Gaudi 2 TPC BF16 NaN bit pattern (positive, all fraction bits set).
pub const BF16_CANONICAL_NAN: u16 = 0x7fff;

const PINS: &str = include_str!("reduce.sha384");

/// Floating-point element type supported by [`FixedOrderReduce`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduceDtype {
    /// IEEE-754 single precision (64 lanes per 256-byte TPC row).
    Fp32,
    /// Brain floating point (128 lanes per 256-byte TPC row).
    Bf16,
}

impl ReduceDtype {
    /// Matching TPC tensor descriptor element type.
    pub const fn element(self) -> Element {
        match self {
            Self::Fp32 => Element::F32,
            Self::Bf16 => Element::Bf16,
        }
    }

    /// Bytes per scalar element (`4` for FP32, `2` for BF16).
    pub const fn element_bytes(self) -> usize {
        match self {
            Self::Fp32 => 4,
            Self::Bf16 => 2,
        }
    }

    /// Elements per 256-byte TPC vector row (`64` for FP32, `128` for BF16).
    pub const fn lanes_per_row(self) -> u32 {
        match self {
            Self::Fp32 => 64,
            Self::Bf16 => 128,
        }
    }

    /// Lowercase manifest / diagnostic tag (`"fp32"` or `"bf16"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Bf16 => "bf16",
        }
    }

    const fn compiler_type(self) -> &'static str {
        match self {
            Self::Fp32 => "f32",
            Self::Bf16 => "bf16",
        }
    }
}

/// Pinned, engine-agnostic native TPC reduction kernel summing `inputs`
/// (`2..=8`) shards strictly in left-to-right slot order `0, 1, ..., inputs - 1`
/// with unroll width `1` (supporting any positive 256-byte multiple).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FixedOrderReduce {
    pub dtype: ReduceDtype,
    pub inputs: usize,
}

const FP32_OPS_2: &[Operand] = &[
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Output(Element::F32),
];
const FP32_OPS_3: &[Operand] = &[
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Output(Element::F32),
];
const FP32_OPS_4: &[Operand] = &[
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Output(Element::F32),
];
const FP32_OPS_5: &[Operand] = &[
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Output(Element::F32),
];
const FP32_OPS_6: &[Operand] = &[
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Output(Element::F32),
];
const FP32_OPS_7: &[Operand] = &[
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Output(Element::F32),
];
const FP32_OPS_8: &[Operand] = &[
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Input(Element::F32),
    Operand::Output(Element::F32),
];

const BF16_OPS_2: &[Operand] = &[
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Output(Element::Bf16),
];
const BF16_OPS_3: &[Operand] = &[
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Output(Element::Bf16),
];
const BF16_OPS_4: &[Operand] = &[
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Output(Element::Bf16),
];
const BF16_OPS_5: &[Operand] = &[
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Output(Element::Bf16),
];
const BF16_OPS_6: &[Operand] = &[
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Output(Element::Bf16),
];
const BF16_OPS_7: &[Operand] = &[
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Output(Element::Bf16),
];
const BF16_OPS_8: &[Operand] = &[
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Input(Element::Bf16),
    Operand::Output(Element::Bf16),
];

fn validate_rows<const LANES: u32>(
    tensors: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<()> {
    if !scalars.is_empty() {
        return Err(Error::Length);
    }
    let rows = space.grid[1];
    if rows == 0
        || space.base != [0; 5]
        || space.grid != [1, rows, 1, 1, 1]
        || space.box_size[0] != 1
        || space.box_size[1] == 0
        || space.box_size[2] != 1
        || space.box_size[3] != 1
        || space.box_size[4] != 1
    {
        return Err(Error::Job);
    }
    for t in tensors {
        if *t != Tensor::dense(t.buffer, &[LANES, rows])? {
            return Err(Error::Job);
        }
    }
    Ok(())
}

impl FixedOrderReduce {
    /// Fixed-order FP32 sum across `inputs` (`2..=8`) dense shards.
    pub const fn fp32(inputs: usize) -> Self {
        Self {
            dtype: ReduceDtype::Fp32,
            inputs,
        }
    }

    /// Fixed-order BF16 sum across `inputs` (`2..=8`) dense shards.
    pub const fn bf16(inputs: usize) -> Self {
        Self {
            dtype: ReduceDtype::Bf16,
            inputs,
        }
    }

    /// Enumerate all 14 pinned `(dtype, inputs)` reduction kernels (`2..=8` cards).
    pub fn supported() -> impl Iterator<Item = Self> {
        [ReduceDtype::Fp32, ReduceDtype::Bf16]
            .into_iter()
            .flat_map(|dtype| {
                (MIN_REDUCE_INPUTS..=MAX_REDUCE_INPUTS).map(move |inputs| Self { dtype, inputs })
            })
    }

    /// Manifest filename key (e.g. `"reduce-fp32-4-1.bin"`).
    pub fn name(self) -> String {
        format!("reduce-{}-{}-1.bin", self.dtype.as_str(), self.inputs)
    }

    fn check(self) -> Result<()> {
        if !(MIN_REDUCE_INPUTS..=MAX_REDUCE_INPUTS).contains(&self.inputs) {
            return Err(Error::Length);
        }
        Ok(())
    }

    fn operands(self) -> Result<&'static [Operand]> {
        match (self.dtype, self.inputs) {
            (ReduceDtype::Fp32, 2) => Ok(FP32_OPS_2),
            (ReduceDtype::Fp32, 3) => Ok(FP32_OPS_3),
            (ReduceDtype::Fp32, 4) => Ok(FP32_OPS_4),
            (ReduceDtype::Fp32, 5) => Ok(FP32_OPS_5),
            (ReduceDtype::Fp32, 6) => Ok(FP32_OPS_6),
            (ReduceDtype::Fp32, 7) => Ok(FP32_OPS_7),
            (ReduceDtype::Fp32, 8) => Ok(FP32_OPS_8),
            (ReduceDtype::Bf16, 2) => Ok(BF16_OPS_2),
            (ReduceDtype::Bf16, 3) => Ok(BF16_OPS_3),
            (ReduceDtype::Bf16, 4) => Ok(BF16_OPS_4),
            (ReduceDtype::Bf16, 5) => Ok(BF16_OPS_5),
            (ReduceDtype::Bf16, 6) => Ok(BF16_OPS_6),
            (ReduceDtype::Bf16, 7) => Ok(BF16_OPS_7),
            (ReduceDtype::Bf16, 8) => Ok(BF16_OPS_8),
            _ => Err(Error::Length),
        }
    }

    /// Deterministic SSA source for strict left-to-right addition
    /// `(((s0 + s1) + s2) + ... + s_{inputs-1})`.
    pub fn source(self) -> Result<String> {
        self.check()?;
        let ty = self.dtype.compiler_type();
        let mut src = String::new();
        for i in 0..self.inputs {
            let _ = writeln!(src, "input s{i} {ty}");
        }
        let _ = writeln!(src, "a1 = add s0 s1");
        for i in 2..self.inputs {
            let _ = writeln!(src, "a{i} = add a{} s{i}", i - 1);
        }
        let _ = writeln!(src, "output a{}", self.inputs - 1);
        Ok(src)
    }

    /// Expected SHA-384 digest from the checked-in manifest.
    pub fn pin(self) -> Result<[u8; 48]> {
        self.check()?;
        super::bind::pin(PINS, &self.name())
    }

    /// Emit raw packed Gaudi 2 TPC instructions and verify encoding, hazards,
    /// and pinned SHA-384 digest.
    pub fn emit(self) -> Result<Vec<u8>> {
        let src = self.source()?;
        let program = Program::parse(&src).map_err(|_| Error::Job)?;
        let image = program.compile(1).map_err(|_| Error::Job)?;
        self.verify(&image.text)?;
        Ok(image.text)
    }

    /// Independently recompile, verify packed instruction fields, dependencies,
    /// stale-scalar absence, zero H6 dependency, and pinned SHA-384 digest.
    pub fn verify(self, text: &[u8]) -> Result<Report> {
        let src = self.source()?;
        let program = Program::parse(&src).map_err(|_| Error::Job)?;
        let report = program.verify(1, text).map_err(|_| Error::Job)?;
        if sha384(text) != self.pin()? {
            return Err(Error::Job);
        }
        Ok(report)
    }

    /// Construct the pinned [`KernelSpec`] for this reduction kernel.
    pub fn spec(self) -> Result<KernelSpec<'static>> {
        let operands = self.operands()?;
        let validate = match self.dtype {
            ReduceDtype::Fp32 => validate_rows::<64>,
            ReduceDtype::Bf16 => validate_rows::<128>,
        };
        Ok(KernelSpec {
            text_sha384: self.pin()?,
            operands,
            scalar_words: 0,
            validate,
        })
    }

    /// Authenticate raw kernel text via [`KernelSpec::authenticate`] (enforcing
    /// SHA-384 pin, exclusion checks, and stale-scalar hazard rejection).
    pub fn authenticate(self, kernel: Kernel<'_>) -> Result<Authenticated<'_>> {
        self.verify(kernel.text())?;
        self.spec()?.authenticate(kernel)
    }

    /// Match an authenticated kernel SHA-384 digest against the 14 pinned
    /// fixed-order reduction kernels.
    pub fn identify(digest: &[u8; 48]) -> Option<Self> {
        Self::supported().find(|plan| plan.pin().ok().as_ref() == Some(digest))
    }

    /// Build dense `[lanes, rows]` tensor views (inputs in exact slot order
    /// `0..inputs`, followed by `output`) and a balanced 24-TPC [`IndexSpace`].
    pub fn launch_views(
        self,
        inputs: &[Span],
        output: Span,
    ) -> Result<(Vec<Tensor>, IndexSpace)> {
        self.check()?;
        if inputs.len() != self.inputs
            || output.bytes() < ROW_BYTES
            || !output.bytes().is_multiple_of(ROW_BYTES)
            || inputs.iter().any(|s| s.bytes() != output.bytes())
        {
            return Err(Error::Length);
        }
        let rows = u32::try_from(output.bytes() / ROW_BYTES).map_err(|_| Error::Length)?;
        let lanes = self.dtype.lanes_per_row();
        let mut views = Vec::with_capacity(self.inputs + 1);
        for &span in inputs {
            views.push(Tensor::dense(span, &[lanes, rows])?);
        }
        views.push(Tensor::dense(output, &[lanes, rows])?);
        let space = IndexSpace {
            base: [0; 5],
            grid: [1, rows, 1, 1, 1],
            box_size: [1, rows.div_ceil(24), 1, 1, 1],
            first_tpc: 0,
        };
        Ok((views, space))
    }

    /// Evaluate the exact fixed-order Gaudi 2 TPC reference sum over `shards`
    /// in slice order `0, 1, ..., inputs - 1`.
    pub fn eval_shards(self, shards: &[&[u8]]) -> Result<Vec<u8>> {
        self.check()?;
        if shards.len() != self.inputs {
            return Err(Error::Length);
        }
        sum_shards(self.dtype, shards)
    }
}

#[inline]
fn flush_subnormal_f32(x: f32) -> f32 {
    if x.is_subnormal() {
        0.0_f32.copysign(x)
    } else {
        x
    }
}

/// Widen a raw BF16 bit pattern to `f32` without rounding.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Round an `f32` value to BF16 using round-to-nearest-even with Gaudi 2 TPC
/// canonical NaN (`0x7fff`) and subnormal flush-to-zero after rounding.
#[inline]
pub fn f32_to_bf16_tpc(x: f32) -> u16 {
    if x.is_nan() {
        return BF16_CANONICAL_NAN;
    }
    let bits = x.to_bits();
    if (bits & 0x7fff_ffff) >= 0x7f80_0000 {
        return (bits >> 16) as u16;
    }
    let rounded = (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
    if (rounded & 0x7f80) == 0 && (rounded & 0x007f) != 0 {
        rounded & 0x8000
    } else {
        rounded
    }
}

/// Exact Gaudi 2 TPC `ADD.F32` semantics (FTZ inputs & outputs, IEEE-754 RNE,
/// canonical NaN `0x7fff_ffff`).
#[inline]
pub fn fp32_add_tpc(a: u32, b: u32) -> u32 {
    let x = flush_subnormal_f32(f32::from_bits(a));
    let y = flush_subnormal_f32(f32::from_bits(b));
    let sum = flush_subnormal_f32(x + y);
    if sum.is_nan() {
        FP32_CANONICAL_NAN
    } else {
        sum.to_bits()
    }
}

/// Exact Gaudi 2 TPC `ADD.BF16` semantics (FTZ inputs, exact FP32 sum, RNE to
/// BF16 before output FTZ, canonical NaN `0x7fff`).
#[inline]
pub fn bf16_add_tpc(a: u16, b: u16) -> u16 {
    let x = flush_subnormal_f32(bf16_to_f32(a));
    let y = flush_subnormal_f32(bf16_to_f32(b));
    let sum = x + y;
    f32_to_bf16_tpc(sum)
}

/// Sum equal-length little-endian FP32 byte slices strictly in left-to-right
/// order `(((shards[0] + shards[1]) + shards[2]) + ...)`.
pub fn sum_fp32_shards(shards: &[&[u8]]) -> Result<Vec<u8>> {
    if shards.len() < 2 {
        return Err(Error::Length);
    }
    let len = shards[0].len();
    if len == 0 || !len.is_multiple_of(4) || shards.iter().any(|s| s.len() != len) {
        return Err(Error::Length);
    }
    let mut out = vec![0u8; len];
    for off in (0..len).step_by(4) {
        let mut acc = u32::from_le_bytes(shards[0][off..off + 4].try_into().unwrap());
        for shard in &shards[1..] {
            let rhs = u32::from_le_bytes(shard[off..off + 4].try_into().unwrap());
            acc = fp32_add_tpc(acc, rhs);
        }
        out[off..off + 4].copy_from_slice(&acc.to_le_bytes());
    }
    Ok(out)
}

/// Sum equal-length little-endian BF16 byte slices strictly in left-to-right
/// order `(((shards[0] + shards[1]) + shards[2]) + ...)`.
pub fn sum_bf16_shards(shards: &[&[u8]]) -> Result<Vec<u8>> {
    if shards.len() < 2 {
        return Err(Error::Length);
    }
    let len = shards[0].len();
    if len == 0 || !len.is_multiple_of(2) || shards.iter().any(|s| s.len() != len) {
        return Err(Error::Length);
    }
    let mut out = vec![0u8; len];
    for off in (0..len).step_by(2) {
        let mut acc = u16::from_le_bytes([shards[0][off], shards[0][off + 1]]);
        for shard in &shards[1..] {
            let rhs = u16::from_le_bytes([shard[off], shard[off + 1]]);
            acc = bf16_add_tpc(acc, rhs);
        }
        out[off..off + 2].copy_from_slice(&acc.to_le_bytes());
    }
    Ok(out)
}

/// Sum equal-length shards of `dtype` strictly in left-to-right slice order.
pub fn sum_shards(dtype: ReduceDtype, shards: &[&[u8]]) -> Result<Vec<u8>> {
    match dtype {
        ReduceDtype::Fp32 => sum_fp32_shards(shards),
        ReduceDtype::Bf16 => sum_bf16_shards(shards),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{arena::Arena, tpc::{Cache, KERNEL_BYTES}};

    type Row = [u32; 64];

    /// Independent bit-level Gaudi 2 packed VLIW interpreter for unroll-1
    /// reduction kernels, directly executing the emitted machine-code bytes
    /// with Gaudi 2 TPC `ADD.F32` / `ADD.BF16` semantics.
    fn execute_vliw_row(text: &[u8], tensors: &mut [Row]) {
        let mut v = [[0u32; 64]; 40];
        let mut body = false;
        let mut issue = |alu: u128, mem: u128, in_loop: bool| {
            let load = (mem >> 18) & 31;
            if in_loop && load == 17 {
                let reg = ((mem >> 10) & 255) as usize;
                let slot = ((mem >> 23) & 511) as usize;
                v[reg] = tensors[slot];
            }
            if in_loop && (mem >> 61) & 31 == 11 {
                let slot = ((mem >> 53) & 255) as usize;
                let reg = ((mem >> 66) & 255) as usize;
                tensors[slot] = v[reg];
            }
            let op = (alu >> 45) & 63;
            if op == 63 {
                return;
            }
            let a = ((alu >> 51) & 255) as usize;
            let b = ((alu >> 59) & 255) as usize;
            let d = ((alu >> 67) & 255) as usize;
            let ty = (alu >> 75) & 15;
            v[d] = std::array::from_fn(|i| match (op, ty) {
                (2, 0) => fp32_add_tpc(v[a][i], v[b][i]),
                (2, 1) => {
                    let lo = bf16_add_tpc(v[a][i] as u16, v[b][i] as u16);
                    let hi = bf16_add_tpc((v[a][i] >> 16) as u16, (v[b][i] >> 16) as u16);
                    u32::from(lo) | (u32::from(hi) << 16)
                }
                _ => panic!("unexpected vector op={op} ty={ty} in reduction kernel"),
            });
        };
        for word in text.chunks_exact(32) {
            let lo = u128::from_le_bytes(word[..16].try_into().unwrap());
            let hi = u128::from_le_bytes(word[16..].try_into().unwrap());
            if lo & 255 == 0x88 {
                body = true;
                continue;
            }
            if lo & 1 == 0 {
                if (lo >> 2) & 63 == 32 {
                    break;
                }
                issue(lo, hi, body);
            } else {
                for half in [lo, hi] {
                    if half & 3 == 1 {
                        issue(half, 31 << 18 | 31 << 61, body);
                    } else {
                        issue(63 << 45, half, body);
                    }
                }
            }
        }
    }

    fn row_to_bytes(row: &Row) -> Vec<u8> {
        row.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn bytes_to_row(bytes: &[u8]) -> Row {
        std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
    }

    #[test]
    fn all_fourteen_reduction_kernels_emit_authenticate_and_match_vliw_bit_exact() {
        let pool = Arena::hbm(0x1001_6000_8000_0000, 16 << 20).unwrap().backing();
        let code = pool.subspan(0, KERNEL_BYTES).unwrap();
        let mut seen_digests = std::collections::BTreeSet::new();

        for plan in FixedOrderReduce::supported() {
            let text = plan.emit().unwrap_or_else(|e| panic!("emit {}: {e:?}", plan.name()));
            let digest = sha384(&text);
            assert!(seen_digests.insert(digest), "duplicate digest for {}", plan.name());
            assert_eq!(FixedOrderReduce::identify(&digest), Some(plan));

            let auth = plan
                .authenticate(Kernel::binary(&text).unwrap())
                .unwrap_or_else(|e| panic!("auth {}: {e:?}", plan.name()));
            assert!(!auth.needs_h6());
            assert_eq!(auth.digest(), digest);

            // Launch validation across 256 B (1 row) and 9 MiB (36,864 rows).
            let inputs: Vec<Span> = (0..plan.inputs)
                .map(|i| pool.subspan(KERNEL_BYTES + (i as u64) * 4096, 1024).unwrap())
                .collect();
            let output = pool
                .subspan(KERNEL_BYTES + (plan.inputs as u64) * 4096, 1024)
                .unwrap();
            let (views, space) = plan.launch_views(&inputs, output).unwrap();
            auth.launch(&[pool], code, &views, &[], space, Cache::Prefetch)
                .unwrap();

            // Execute emitted VLIW bytes on order-sensitive cancellation, tie-to-even,
            // signed zero, subnormal FTZ, infinity, and NaN lanes.
            let mut tensors = vec![[0u32; 64]; plan.inputs + 1];
            match plan.dtype {
                ReduceDtype::Fp32 => {
                    for (s, row) in tensors.iter_mut().take(plan.inputs).enumerate() {
                        for (lane, slot) in row.iter_mut().enumerate() {
                            let bits = match (lane, s) {
                                // Strict order-sensitive cancellation:
                                // (2^24 + (-2^24)) + 1.0 = 1.0, whereas (2^24 + 1.0) + (-2^24) = 0.0!
                                (0, 0) => 16_777_216.0_f32.to_bits(),
                                (0, 1) => (-16_777_216.0_f32).to_bits(),
                                (0, _) => 1.0_f32.to_bits(),
                                // Reverse cancellation: ((1.0 + 2^24) + (-2^24)) = 0.0!
                                (1, 0) => 1.0_f32.to_bits(),
                                (1, 1) => 16_777_216.0_f32.to_bits(),
                                (1, 2) => (-16_777_216.0_f32).to_bits(),
                                (1, _) => 0.25_f32.to_bits(),
                                // RNE tie at 2^23 + 0.5 (even -> 2^23) vs (2^23 + 1) + 0.5 (odd -> 2^23 + 2)
                                (2, 0) => 8_388_608.0_f32.to_bits(),
                                (2, 1) => 0.5_f32.to_bits(),
                                (2, _) => 0.0_f32.to_bits(),
                                (3, 0) => 8_388_609.0_f32.to_bits(),
                                (3, 1) => 0.5_f32.to_bits(),
                                (3, _) => 0.0_f32.to_bits(),
                                // Signed zeros: -0.0 + -0.0 = -0.0
                                (4, _) => 0x8000_0000,
                                // Subnormal FTZ
                                (5, 0) => 0x0000_0001,
                                (5, 1) => 0x007f_ffff,
                                (5, _) => 0x0000_0000,
                                // +inf + -inf -> canonical NaN 0x7fff_ffff
                                (6, 0) => f32::INFINITY.to_bits(),
                                (6, 1) => f32::NEG_INFINITY.to_bits(),
                                (6, _) => 1.0_f32.to_bits(),
                                // Non-canonical NaN propagation -> canonical 0x7fff_ffff
                                (7, 0) => 0x7fc0_1234,
                                (7, _) => 2.5_f32.to_bits(),
                                // Varied normal values
                                _ => {
                                    let v = ((lane * 17 + s * 31) as f32) * 0.125
                                        - ((s * 7) as f32) * 0.25;
                                    v.to_bits()
                                }
                            };
                            *slot = bits;
                        }
                    }
                }
                ReduceDtype::Bf16 => {
                    for (s, row) in tensors.iter_mut().take(plan.inputs).enumerate() {
                        for (word, slot) in row.iter_mut().enumerate() {
                            let lane_val = |lane: usize| -> u16 {
                                match (lane, s) {
                                    // Order-sensitive BF16 cancellation:
                                    // (256.0 + -256.0) + 1.0 = 1.0, whereas (256.0 + 1.0) + -256.0 = 0.0!
                                    (0, 0) => 0x4380, // 256.0
                                    (0, 1) => 0xc380, // -256.0
                                    (0, _) => 0x3f80, // 1.0
                                    // Tie-to-even: 256.0 + 1.0 -> 256.0 (even)
                                    (1, 0) => 0x4380,
                                    (1, 1) => 0x3f80,
                                    (1, _) => 0x0000,
                                    // Tie-to-even: 258.0 + 1.0 -> 260.0 (even)
                                    (2, 0) => 0x4381,
                                    (2, 1) => 0x3f80,
                                    (2, _) => 0x0000,
                                    // Signed zeros: -0.0 + -0.0 = -0.0
                                    (3, _) => 0x8000,
                                    // Subnormal FTZ
                                    (4, 0) => 0x0001,
                                    (4, 1) => 0x007f,
                                    (4, _) => 0x0000,
                                    // +inf + -inf -> canonical BF16 NaN 0x7fff
                                    (5, 0) => 0x7f80,
                                    (5, 1) => 0xff80,
                                    (5, _) => 0x3f80,
                                    // Non-canonical BF16 NaN -> 0x7fff
                                    (6, 0) => 0x7fc1,
                                    (6, _) => 0x4000,
                                    // Overflow to +inf
                                    (7, 0) => 0x7f7f,
                                    (7, 1) => 0x7f7f,
                                    (7, _) => 0x0000,
                                    _ => {
                                        let v = ((lane * 13 + s * 23) % 61) as f32 * 0.25 - 7.5;
                                        f32_to_bf16_tpc(v)
                                    }
                                }
                            };
                            let lo = lane_val(2 * word);
                            let hi = lane_val(2 * word + 1);
                            *slot = u32::from(lo) | (u32::from(hi) << 16);
                        }
                    }
                }
            }

            let raw_inputs: Vec<Vec<u8>> = tensors[..plan.inputs].iter().map(row_to_bytes).collect();
            let refs: Vec<&[u8]> = raw_inputs.iter().map(Vec::as_slice).collect();
            let expected = plan.eval_shards(&refs).unwrap();

            execute_vliw_row(&text, &mut tensors);
            assert_eq!(tensors[plan.inputs], bytes_to_row(&expected));

            // Prove order sensitivity explicitly on lane 0 for >= 3 inputs.
            if plan.inputs >= 3 {
                let mut reordered = refs.clone();
                reordered.swap(1, 2);
                let permuted = plan.eval_shards(&reordered).unwrap();
                assert_ne!(
                    &expected[..plan.dtype.element_bytes()],
                    &permuted[..plan.dtype.element_bytes()],
                    "lane 0 must distinguish card order for {}",
                    plan.name()
                );
            }
        }
    }

    #[test]
    fn rounding_nan_and_ftz_edge_cases() {
        // FP32 RNE ties (ULP = 1.0 at 2^23 = 8,388,608)
        assert_eq!(
            fp32_add_tpc(8_388_608.0_f32.to_bits(), 0.5_f32.to_bits()),
            8_388_608.0_f32.to_bits()
        );
        assert_eq!(
            fp32_add_tpc(8_388_609.0_f32.to_bits(), 0.5_f32.to_bits()),
            8_388_610.0_f32.to_bits()
        );
        assert_eq!(
            fp32_add_tpc(f32::INFINITY.to_bits(), f32::NEG_INFINITY.to_bits()),
            FP32_CANONICAL_NAN
        );
        assert_eq!(fp32_add_tpc(0x7fc0_0001, 0), FP32_CANONICAL_NAN);
        assert_eq!(fp32_add_tpc(0x8000_0000, 0x8000_0000), 0x8000_0000);
        assert_eq!(fp32_add_tpc(0x8000_0000, 0x0000_0000), 0x0000_0000);
        assert_eq!(fp32_add_tpc(0x0000_0001, 0x007f_ffff), 0x0000_0000);

        // BF16 RNE ties, overflow, NaN, signed zero, FTZ
        assert_eq!(bf16_add_tpc(0x4380, 0x3f80), 0x4380); // 256 + 1 -> 256
        assert_eq!(bf16_add_tpc(0x4381, 0x3f80), 0x4382); // 258 + 1 -> 260
        assert_eq!(bf16_add_tpc(0x7f80, 0xff80), BF16_CANONICAL_NAN);
        assert_eq!(bf16_add_tpc(0x7f81, 0x3f80), BF16_CANONICAL_NAN);
        assert_eq!(bf16_add_tpc(0x7f7f, 0x7f7f), 0x7f80);
        assert_eq!(bf16_add_tpc(0x8000, 0x8000), 0x8000);
        assert_eq!(bf16_add_tpc(0x8000, 0x0000), 0x0000);
        assert_eq!(bf16_add_tpc(0x0001, 0x007f), 0x0000);
    }

    #[test]
    fn refuses_out_of_range_inputs_and_tampered_binary() {
        assert!(FixedOrderReduce::fp32(1).emit().is_err());
        assert!(FixedOrderReduce::bf16(9).emit().is_err());
        let plan = FixedOrderReduce::fp32(4);
        let mut text = plan.emit().unwrap();
        text[0] ^= 1;
        assert!(plan.verify(&text).is_err());
        assert!(plan.authenticate(Kernel::binary(&text).unwrap()).is_err());
    }
}
