// SPDX-License-Identifier: MIT OR Apache-2.0
//! Inverse field decoder. Reject unknown forms, predicates, nonzero
//! reserved bits, noncanonical immediates, hazards and uncovered vectors.
use super::{
    Error, Operation, Plan, Report, Result,
    isa::{
        Bundle,
        Inst::{self, *},
        Math::{self, *},
        Pack, Table, Unpack,
    },
    lower::Code,
    schedule::{Producer, registers},
};
use crate::tpc::native::{self, decode};
use std::collections::BTreeSet;

#[cfg(test)]
pub(in crate::tpc::native) mod mutations;

fn field(x: u128, at: u32, n: u32) -> u8 {
    ((x >> at) & ((1 << n) - 1)) as u8
}

#[derive(Clone, Copy, Debug)]
struct Raw {
    alu: Option<u128>,
    mem: Option<u128>,
    imm: u32,
    packed: bool,
}

const SLOTS: u128 = (1 << 96) - 1;

fn split(bytes: &[u8]) -> Result<Vec<Raw>> {
    let mut result = Vec::new();
    for word in bytes.chunks_exact(32) {
        let a = u128::from_le_bytes(word[..16].try_into().unwrap());
        let b = u128::from_le_bytes(word[16..].try_into().unwrap());
        if a & 3 == 0 && b & 3 == 0 {
            result.push(Raw {
                alu: Some(a & SLOTS),
                mem: Some(b),
                imm: (a >> 96) as u32,
                packed: false,
            });
        } else {
            for half in [a, b] {
                let payload = half & (SLOTS - 3);
                let (alu, mem) = match half & 3 {
                    1 => (Some(payload), None),
                    3 => (None, Some(payload)),
                    _ => return Err(Error::Job),
                };
                result.push(Raw {
                    alu,
                    mem,
                    imm: (half >> 96) as u32,
                    packed: true,
                });
            }
        }
    }
    Ok(result)
}

impl Raw {
    fn base(self) -> Result<native::Bundle> {
        decode::issue(self.alu, self.mem, self.imm)
    }

    fn parse(self) -> Result<Bundle> {
        let mut b = [None; 4];
        let extra = self.mem.unwrap_or(0) >> 96;
        if let Some(m) = self.mem {
            if field(m, 32, 6) != 0 || (m >> 81) & 0x7fff != 0 || m >> 112 != 0 {
                return Err(Error::Job);
            }
            let a = field(m, 2, 8);
            let d = field(m, 10, 8);
            let id = ((m >> 23) & 511) as u32;
            b[0] = match (field(m, 18, 5), a, d, id, field(m, 38, 7)) {
                (31, 0, 0, 0, 0) => None,
                (4, 96, 130..=137, 8, 0) => Some(Counter(d - 130)),
                (4, 112, 130..=137, 4, 0) => Some(Column(d - 130, 0)),
                (4, 127, 130..=137, 4, 0) if self.imm > 0 => Some(Column(d - 130, self.imm)),
                (17, 130..=137, 0..40, 0..=14, 0) => Some(Load(a - 130, id as u8, d)),
                (17, 130..=137, 0..40, 0..=2, sw) => {
                    let mode = match sw {
                        16 => Unpack::Half,
                        18 => Unpack::Byte,
                        22 => Unpack::Nibble,
                        _ => return Err(Error::Job),
                    };
                    Some(LoadUnpack(a - 130, id as u8, d, mode))
                }
                (5, 0..40, 0..40, 0, 0) => Some(Move(d, a)),
                (5, 112, 0..40, 16, 0) => Some(Clear(d)),
                (5, 64, 0..40, 32, 0) => Some(Epsilon(d)),
                (9, 0..40, 0..40, 0x8a, 1) => Some(Lookup(Table::Exp, a, d)),
                (9, 0..40, 0..40, 0x120, 1) => Some(Lookup(Table::Recip, a, d)),
                (9, 0..40, 0..40, 1, 0) => Some(Lookup(Table::Rsqrt0, a, d)),
                (7, 0..40, 0..39, 1, 0) if d.is_multiple_of(2) => {
                    Some(Lookup(Table::Rsqrt12, a, d))
                }
                _ => return Err(Error::Job),
            };
            b[3] = match (
                field(m, 61, 5),
                field(m, 45, 8),
                field(m, 53, 8),
                field(m, 66, 8),
                field(m, 74, 7),
            ) {
                (31, 0, 0, 0, 0) => None,
                (11, r @ 130..=137, t @ 1..=15, v @ 0..40, 0) => Some(Store(r - 130, t, v)),
                (11, r @ 130..=137, t @ 1..=3, v @ 0..40, sw) => {
                    let mode = match sw {
                        4 => Pack::WordToHalf,
                        20 => Pack::HalfToByte,
                        36 => Pack::WordToByte,
                        _ => return Err(Error::Job),
                    };
                    Some(StorePack(r - 130, t, v, mode))
                }
                _ => return Err(Error::Job),
            };
        }
        if let Some(x) = self.alu {
            if field(x, 33, 5) != 0 || field(x, 79, 6) != 0 || x >> 92 != 0 {
                return Err(Error::Job);
            }
            b[1] = match (
                field(x, 2, 6),
                field(x, 8, 7),
                field(x, 15, 7),
                field(x, 22, 7),
                field(x, 29, 4),
                field(x, 38, 7),
            ) {
                (63, 0, 0, 0, 0, 0) => None,
                (2, a @ 113..=119, 66, d @ 67..=73, 2, 8) if a == d + 46 => Some(Offset(d - 66)),
                _ => return Err(Error::Job),
            };
            if x >> 45 != 63 || extra != 0 {
                b[2] = Some(self.vector(x, extra)?);
            }
        }
        let mut used = false;
        for op in b.iter().flatten() {
            let needed = op.immediate();
            if needed != 0 {
                if needed != self.imm {
                    return Err(Error::Job);
                }
                used = true;
            }
        }
        if !used && self.imm != 0 {
            return Err(Error::Job);
        }
        Ok(b)
    }

    fn vector(self, x: u128, extra: u128) -> Result<Inst> {
        let a = field(x, 51, 8);
        let b = field(x, 59, 8);
        let d = field(x, 67, 8);
        let c = extra as u8;
        let e = (extra >> 8) as u8;
        if d >= 40 {
            return Err(Error::Job);
        }
        let key = (field(x, 45, 6), field(x, 75, 4), field(x, 85, 7));
        let f: Math = match (key, a, b) {
            ((8, 0, 0), 127, 0) => Literal(self.imm),
            ((16, 2, 0), 0..40, 0..40) => BitsAnd(a, b),
            ((17, 2, 0), 0..40, 0..40) => BitsXor(a, b),
            ((2, 2, 0), 0..40, 0..40) => AddWord(a, b),
            ((8, 1, 0), 112, 0) => Zero,
            ((8, 0, 0), 0..40, 0) => Copy(a),
            ((8, 0, 0), 42, 0) => LaneId,
            ((16, 3, 0), 0..40, 119 | 120) => And32(a, b - 112),
            ((20, 3, 0), 0..40, 114) => Shl32(a, 2),
            ((17, 3, 0), 0..40, 113 | 114 | 116) => Xor32(a, b - 112),
            ((15, 3, 0), 0..40, 127) => HighBit(a),
            ((15, 2, 0), 0..40, 0..40) => Or32(a, b),
            ((22, 1, 0), 0..40, 0) if d.is_multiple_of(2) => Widen(a),
            ((22, 0, 0), 0..39, 1) if a.is_multiple_of(2) => Narrow(a),
            ((0, 0, 0), 0..40, 0..40) => Mac(a, b),
            ((0, 0, 0), 0..40, 127) => MeanAcc(a, self.imm),
            ((1, 0, 0), 0..40, 0..40) => Mul(a, b),
            ((2, 0, 0), 0..40, 0..40) => Add(a, b),
            ((2, 0, 0), 0..40, 127) => AddOne(a),
            ((3, 0, 0), 0..40, 0..40) => Sub(a, b),
            ((50, 0, 0), 0..40, 63) => Group(a),
            ((44, 0, 0), 0..40, 0..40) => Shuffle(a, b),
            ((30, 0, 0), 0..40, 0) => Class(a),
            ((47, 0, 0), 0..40, 80) if d.is_multiple_of(2) => Interval(a),
            ((52, 0, 1), 0..40, _) if b == a => Rsqrt(a),
            ((8, 1, 0), 127, 0) => match self.imm {
                0x3f00 => Half,
                0x7f80 => PosInf,
                0xff80 => NegInf,
                _ => return Err(Error::Job),
            },
            ((17, 1, 0), 0..40, 127) => Neg(a),
            ((30, 1, 0), 0..40, 0) => Class16(a),
            ((0, 1, 0), 0..40, 127) if matches!(self.imm, 0x3fb9 | 0xbf30 | 0xbbb9) => {
                Mac16(a, self.imm as u16)
            }
            ((27, 1, 3), 0..40, 7) => Floor(a),
            ((22, 1, 3), 0..40, 71) => Int16(a),
            ((20, 7, 0), 0..40, 119) => Exponent(a),
            ((2, 1, 0), 0..40, 127) if self.imm == 0x3fc0 => Shifted(a),
            ((2, 1, 0), 0..40, 127) => AddOne16(a),
            ((3, 8, 1), 0..40, 127) => Index(a),
            ((2, 7, 0), 0..40, 0..40) => Scale(a, b),
            ((52, 1, 4), 0..40, _) if b == a => Exp(a),
            ((16, 8, 0), 0..40, 127) if self.imm == 0x7f => Mantissa(a),
            ((1, 1, 0), 0..40, 0..40) => Mul16(a, b),
            ((2, 1, 0), 0..40, 0..40) => Add16(a, b),
            ((0, 1, 4), 0..40, 0..40) if d.is_multiple_of(2) => DotAcc16(a, b),
            ((22, 1, 16), 0..39, 13) if a.is_multiple_of(2) => ClipBf16(a),
            ((22, 0, 16), 0..37, 13) if a.is_multiple_of(4) => ClipF32(a),
            ((22, 13, 0), 0..40, 1) if d.is_multiple_of(2) => FromFp8(a),
            ((22, 9, 0), 0..40, 4) if d.is_multiple_of(2) => SignedNibbles(a),
            ((22, 10, 0), 0..40, 5) if d.is_multiple_of(2) => UnsignedNibbles(a),
            ((46, 4, 0), 0..40, 0 | 1) => ExpandGroup(a, b),
            ((22, 4, 0), 0..40, 65) => ByteToBf16(a),
            ((8, 4, 0), 127, 0) if (128..=131).contains(&self.imm) => {
                ScaleLane((self.imm - 128) as u8)
            }
            ((44, 1, 0), 0..40, 0..40) => Shuffle16(a, b),
            _ if !self.packed && a < 40 => {
                let extended = match (key, b, c, e) {
                    ((0, 0, 16), _, 0, _)
                        if a == b && e == a + 1 && a.is_multiple_of(2) && d.is_multiple_of(2) =>
                    {
                        SquareAcc(a)
                    }
                    ((0, 0, 16), 0..40, 0, _)
                        if b == e && a.is_multiple_of(2) && d.is_multiple_of(2) =>
                    {
                        SumAcc(a, b)
                    }
                    ((49, 0, 1), 0xb1 | 0x4e | 0 | 0x50 | 0xfa, 255, 0) => DualGroup(a, b),
                    ((49, 0, 1), 0x50 | 0xfa, 204, 0) => MergeOdd(a, b),
                    ((48, 0, 0), _, _, 0x22) if a == b && a == c => Normalize(a),
                    ((48, 0, 0), 0..40, _, 0x62) if b == c => Restore(a, b),
                    ((37, 1, 0), 127, 0..40, _) if e == a => LowClamp(a, c),
                    ((38, 1, 0), 127, 0..40, _) if e == a => HighClamp(a, c),
                    ((48, 1, 0), _, 0..40, 0x81) if b == a => Reciprocal(a, c),
                    ((38, 8, 0), 127, 0..40, _) if e == d => Underflow(a, c),
                    _ => return Err(Error::Job),
                };
                return Ok(Alu(d, extended));
            }
            _ => return Err(Error::Job),
        };
        if extra != 0 {
            return Err(Error::Job);
        }
        Ok(Alu(d, f))
    }
}

// Recheck scheduled dependencies in actual issue order. A register may
// never be sourced from stale state at the start of a box or iteration.
fn trace<'a>(
    slots: impl Iterator<Item = &'a Bundle>,
    initial: u64,
    fixed: u64,
) -> Result<(u64, usize)> {
    let mut values = initial;
    let mut ready = [Producer::default(); 48];
    let mut lookup = 0;
    for (at, slot) in slots.enumerate() {
        let (mut used, mut changed) = (0, 0);
        for &op in slot.iter().flatten() {
            let (read, write, _) = op.effects();
            if (read & !values) | (write & (fixed | used)) | ((read | write) & changed) != 0
                || registers(read | write).any(|i| at < ready[i].ready(op))
            {
                return Err(Error::Job);
            }
            if matches!(op, Lookup(..)) {
                if at < lookup {
                    return Err(Error::Job);
                }
                lookup = at + 2;
            }
            for i in registers(write) {
                ready[i] = Producer { at, op: Some(op) };
            }
            used |= read;
            changed |= write;
        }
        values |= changed;
    }
    Ok((
        values,
        ready
            .into_iter()
            .filter_map(|v| Some(v.at + v.op?.effects().2))
            .max()
            .unwrap_or(0),
    ))
}

fn coverage(plan: Plan, body: &[Bundle]) -> Result<()> {
    let mut coord = [None; 8];
    let mut missing = BTreeSet::new();
    for row in 0..plan.unroll {
        for col in (0..plan.lanes).step_by(128) {
            missing.insert((false, 0, row, col));
            if matches!(plan.kernel, Operation::RmsNorm | Operation::SiluMul) {
                missing.insert((false, 1, row, col));
                missing.insert((true, 2, row, col));
            } else if plan.kernel == Operation::Silu || col == 0 {
                missing.insert((true, 1, row, col));
            }
        }
    }
    // Activation input registers are live until their final multiply.
    // All loads must precede the first store, including within one issue.
    if matches!(plan.kernel, Operation::Silu | Operation::SiluMul) {
        let mut storing = false;
        for slot in body {
            storing |= slot[3].is_some();
            if storing && slot[0].is_some() {
                return Err(Error::Job);
            }
        }
    }
    for &op in body.iter().flatten().flatten() {
        match op {
            Counter(i) => coord[i as usize] = Some((0, 0)),
            Offset(i) if coord[0] == Some((0, 0)) => coord[i as usize] = Some((i, 0)),
            Column(i, x) => coord[i as usize].as_mut().ok_or(Error::Job)?.1 = x,
            Load(i, t, _) | Store(i, t, _) => {
                let (row, x) = coord[i as usize].ok_or(Error::Job)?;
                if !missing.remove(&(matches!(op, Store(..)), t, row, x)) {
                    return Err(Error::Job);
                }
            }
            Lookup(..) | Alu(..) | Move(..) | Clear(_) => (),
            _ => return Err(Error::Job),
        }
    }
    if !missing.is_empty() || coord.iter().flatten().any(|&(_, x)| x != 0) {
        return Err(Error::Job);
    }
    Ok(())
}

pub(super) fn check(plan: Plan, code: &Code, text: &[u8]) -> Result<Report> {
    let fixed = match plan.kernel {
        Operation::Silu | Operation::SiluMul => (7 << 32) | (1 << 39),
        Operation::RmsNorm => 15 << 8,
        Operation::Sum if plan.unroll == 8 => 15 << 16,
        Operation::Sum => 15 << 8,
        _ if plan.unroll == 8 => 7 << 16,
        _ => 7 << 8,
    };
    check_loop(
        code,
        text,
        plan.args(),
        plan.unroll,
        fixed,
        |setup, body| {
            if plan.unroll == 8 && matches!(plan.kernel, Operation::Silu | Operation::SiluMul) {
                super::phased::check(setup, body, plan.kernel == Operation::SiluMul)?;
            }
            coverage(plan, body)
        },
    )
}

pub(in crate::tpc::native) fn check_loop(
    code: &Code,
    text: &[u8],
    args: u8,
    unroll: u8,
    fixed: u64,
    coverage: impl FnOnce(&[Bundle], &[Bundle]) -> Result<()>,
) -> Result<Report> {
    if !text.len().is_multiple_of(32) || !(32 * 24..=32 * 1024).contains(&text.len()) {
        return Err(Error::Length);
    }
    // One solo LOOP. Count bytes in physical words, never logical issues.
    let mut loops = text
        .chunks_exact(32)
        .enumerate()
        .filter(|(_, w)| w[0] == 0x88);
    let (pc, word) = loops.next().ok_or(Error::Job)?;
    let a = u128::from_le_bytes(word[..16].try_into().unwrap());
    let b = u128::from_le_bytes(word[16..].try_into().unwrap());
    let last = pc + decode::loop_offset(a, b, unroll, args)?;
    if loops.next().is_some() || last < pc + 6 || (last + 6) * 32 != text.len() {
        return Err(Error::Job);
    }
    let setup = split(&text[..pc * 32])?;
    let delay = split(&text[(pc + 1) * 32..(pc + 2) * 32])?;
    let body = split(&text[(pc + 2) * 32..(last + 1) * 32])?;
    let end = split(&text[(last + 1) * 32..])?;
    let mut tail = [native::Bundle::default(); 9];
    tail[2] = native::HALT;
    if delay.len() != 1
        || delay[0].base()? != native::Bundle::default()
        || setup.len() != code.range.len() + code.constants.len()
        || body.len() != code.body.len()
        || body.len() < 6
        || setup[..16].iter().any(|i| !i.packed)
        || !body[0].packed
        || body[body.len() - 4..].iter().any(|i| i.packed)
        || end.len() != tail.len()
        || end[2].packed
    {
        return Err(Error::Job);
    }
    let (range, constants) = setup.split_at(code.range.len());
    for (&raw, expected) in range.iter().zip(&code.range).chain(end.iter().zip(&tail)) {
        if raw.base()? != *expected {
            return Err(Error::Job);
        }
    }
    let parse = |items: &[Raw]| {
        items
            .iter()
            .copied()
            .map(Raw::parse)
            .collect::<Result<Vec<_>>>()
    };
    let constants = parse(constants)?;
    let body = parse(&body)?;
    if constants != code.constants
        || body != code.body
        || body[0] != [Some(Counter(0)), None, None, None]
        || !matches!(
            body[1],
            [
                Some(Load(0, 0, _) | LoadUnpack(0, 0, _, _)),
                None,
                None,
                None
            ]
        )
    {
        return Err(Error::Job);
    }
    // The matched range prologue clears I2. Constants may use it to
    // read a single broadcast row before the first loop counter update.
    let (init, ready) = trace(constants.iter(), 1 << 40, 0)?;
    if ready > constants.len() + 2 || init & fixed != fixed {
        return Err(Error::Job);
    }
    // One iteration in isolation proves initialization. Repeating it with no
    // delay checks the shortest possible distance across the loop back edge.
    let (used, _) = trace(body.iter().chain(&body), fixed, fixed)?;
    coverage(&constants, &body)?;
    let vrf = (used | init) & ((1 << 40) - 1);
    Ok(Report {
        text_bytes: text.len(),
        paired_words: text.chunks_exact(32).filter(|w| w[0] & 1 != 0).count(),
        loop_bundles: body.len(),
        loop_nops: body.iter().filter(|&&b| b == [None; 4]).count(),
        vector_registers: vrf.count_ones() as u8,
    })
}
