// SPDX-License-Identifier: MIT OR Apache-2.0
//! Gaudi 2 Gen3 scalar, vector and load fields, Gen4 store fields.
//! See TPCInstrLayout.cpp and TPCMCInstrInfo.h in CORPUS_TRACEABILITY.
use super::*;

// A full word shares one immediate. Each packed half has its own.
fn immediate(b: Bundle) -> u128 {
    let value: u32 = match (b.load, b.scalar, b.store) {
        (Some(Load::Event), _, _) => 0xff,
        (Some(Load::Config(_)), _, _) | (_, _, Some(Store::Config(_))) => 0x538,
        (_, Some(Scalar::Compatibility(_)), _) => 1 << 24,
        _ => 0,
    };
    u128::from(value) << 96
}

fn arithmetic(b: Bundle) -> u128 {
    let (op, a, b_src, d, ty, mask): (u8, u8, u8, u8, u8, u8) = match b.scalar {
        None => (63, 0, 0, 0, 0, 0),
        Some(Scalar::Compatibility(s)) => (15, s, 0x7f, s, 2, 0),
        Some(Scalar::End) => (2, 0x41, 0x40, 0x43, 2, 0x7c),
        Some(Scalar::ReadStart(s)) => (0x26, 0x40, 0, s, 0, 1),
        Some(Scalar::ReadEnd(s)) => (0x26, 0x43, 0, s, 0, 1),
        Some(Scalar::Coordinate(Row(r))) => (2, 0x70 + r, 0x42, 0x42 + r, 2, 8),
        Some(Scalar::Halt) => (32, 0, 0, 0, 0, 0),
    };
    let spu = (u128::from(op) << 2)
        | (u128::from(a) << 8)
        | (u128::from(b_src) << 15)
        | (u128::from(d) << 22)
        | (u128::from(ty) << 29)
        | (u128::from(mask) << 38);
    let (op, v, arg, dst, ty): (u8, u8, u8, u8, u8) = match b.vector {
        None => (63, 0, 0, 0, 0),
        Some(Vector::Halt) => (32, 0, 0, 0, 0),
        Some(Vector::Splat(s)) => (8, 0x40 + s, 0, 0, 7),
        Some(Vector::Apply(op, Vrf(v))) => match op {
            Alu::AddBf16(Vrf(src)) => (2, src, v, v, 1),
            Alu::MulBf16 => (1, 0, v, v, 1),
            Alu::Xor32 => (17, v, 0x40, v, 2),
            Alu::Add32 => (2, v, 0x41, v, 2),
        },
    };
    spu | (u128::from(op) << 45)
        | (u128::from(v) << 51)
        | (u128::from(arg) << 59)
        | (u128::from(dst) << 67)
        | (u128::from(ty) << 75)
}

fn memory(b: Bundle) -> u128 {
    let (op, src, dst, mask): (u8, u8, u8, u8) = match b.load {
        None => (31, 0, 0, 0),
        Some(Load::Clear(Row(r))) => (4, 0x70, 0x82 + r, 0x7c),
        Some(Load::Event) => (24, 0x7f, 0, 0),
        Some(Load::Config(s)) => (11, 0x7f, 0x40 + s, 1),
        Some(Load::Bias) => (5, 0x40, 1, 0x70),
        Some(Load::Counter) => (4, 0x60, 0x82, 8),
        Some(Load::Tensor(Row(r), Vrf(v))) => (17, 0x82 + r, v, 0),
    };
    let load = (u128::from(src) << 2)
        | (u128::from(dst) << 10)
        | (u128::from(op) << 18)
        | (u128::from(mask) << 23)
        | (u128::from(b.load == Some(Load::Event)) << 38);
    let store = match b.store {
        None => 31 << 61,
        Some(Store::Invalidate) => (21 << 61) | (4 << 74),
        Some(Store::Config(s)) => {
            (0x7f << 45) | (1 << 53) | (5 << 61) | (u128::from(0x40 + s) << 66)
        }
        Some(Store::Tensor(Row(r), Vrf(v))) => {
            (u128::from(0x82 + r) << 45) | (1 << 53) | (11 << 61) | (u128::from(v) << 66)
        }
    };
    load | store
}

/// Encoded slots before packing. Extended vector sources and HALT
/// require a full word even when there is no load or store.
#[derive(Clone, Copy)]
pub(super) struct Issue {
    pub alu: u128,
    pub mem: u128,
    pub imm: u128,
    pub full: bool,
}

impl From<Bundle> for Issue {
    fn from(b: Bundle) -> Self {
        Self {
            alu: arithmetic(b),
            mem: memory(b),
            imm: immediate(b),
            full: b == HALT,
        }
    }
}

impl Issue {
    fn write(self, out: &mut Vec<u8>) {
        out.extend((self.alu | self.imm).to_le_bytes());
        out.extend(self.mem.to_le_bytes());
    }

    fn half(self) -> Option<u128> {
        if self.full {
            None
        } else if self.alu == arithmetic(Bundle::default()) {
            Some(self.mem | self.imm | 3)
        } else if self.mem == memory(Bundle::default()) {
            Some(self.alu | self.imm | 1)
        } else {
            None
        }
    }
}

// A word contains either one full bundle or two compressed issues.
// Never bridge a label, delay slot or the last four loop instructions.
pub(super) fn block<T: Copy + Into<Issue>>(
    out: &mut Vec<u8>,
    mut bundles: &[T],
    packing: Packing,
    tail: usize,
) {
    while let Some((&first, rest)) = bundles.split_first() {
        if packing == Packing::Paired && bundles.len() >= tail + 2 {
            if let (Some(lo), Some(hi)) = (first.into().half(), rest[0].into().half()) {
                out.extend(lo.to_le_bytes());
                out.extend(hi.to_le_bytes());
                bundles = &rest[1..];
                continue;
            }
        }
        first.into().write(out);
        bundles = rest;
    }
}

pub(super) fn emit(code: &Code, packing: Packing) -> Result<Vec<u8>> {
    let mut text = Vec::new();
    block(&mut text, &code.setup, packing, 0);
    let mut body = Vec::new();
    block(&mut body, &code.body, packing, 4);
    finish(text, body, code.start, code.step, packing)
}

pub(super) fn finish(
    mut text: Vec<u8>,
    body: Vec<u8>,
    start: u8,
    step: u8,
    packing: Packing,
) -> Result<Vec<u8>> {
    // LOOP start, end, step, less-than. Its signed relative target is the
    // final full word, measured in physical bytes from the LOOP itself.
    let target = i16::try_from(body.len() + 32).map_err(|_| Error::Length)?;
    let step = u128::from(step);
    let start = u128::from(start);
    let lo = (0x22 << 2)
        | (start << 8)
        | ((start + 1) << 15)
        | (step << 22)
        | (1 << 30)
        | ((target as u128) << 70);
    let hi = step | (2 << 32);
    text.extend(lo.to_le_bytes());
    text.extend(hi.to_le_bytes());
    Issue::from(Bundle::default()).write(&mut text);
    text.extend(body);
    block(&mut text, &[Bundle::default(); 2], packing, 0);
    Issue::from(HALT).write(&mut text);
    block(&mut text, &[Bundle::default(); 6], packing, 0);
    Ok(text)
}
