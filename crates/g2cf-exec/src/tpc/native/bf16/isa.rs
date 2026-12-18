// SPDX-License-Identifier: MIT OR Apache-2.0
//! Gaudi 2 Gen3 vector and load slots and Gen4 stores. Only forms from
//! the reviewed packed controls.
use super::super::encode::Issue;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::tpc::native) enum Table {
    Exp,
    Recip,
    Rsqrt0,
    Rsqrt12,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::tpc::native) enum Math {
    Literal(u32),
    BitsAnd(u8, u8),
    BitsXor(u8, u8),
    AddWord(u8, u8),
    Zero,
    Copy(u8),
    LaneId,
    And32(u8, u8),
    Shl32(u8, u8),
    Xor32(u8, u8),
    HighBit(u8),
    Or32(u8, u8),
    Widen(u8),
    Narrow(u8),
    SquareAcc(u8),
    SumAcc(u8, u8),
    Add(u8, u8),
    AddOne(u8),
    Mul(u8, u8),
    Mac(u8, u8),
    MeanAcc(u8, u32),
    Sub(u8, u8),
    DualGroup(u8, u8),
    Group(u8),
    Shuffle(u8, u8),
    Class(u8),
    Normalize(u8),
    Interval(u8),
    Restore(u8, u8),
    Rsqrt(u8),
    Half,
    PosInf,
    NegInf,
    Neg(u8),
    LowClamp(u8, u8),
    HighClamp(u8, u8),
    Class16(u8),
    Mac16(u8, u16),
    Floor(u8),
    Int16(u8),
    Exponent(u8),
    Shifted(u8),
    Index(u8),
    Scale(u8, u8),
    Exp(u8),
    AddOne16(u8),
    Mantissa(u8),
    Reciprocal(u8, u8),
    Underflow(u8, u8),
    Mul16(u8, u8),
    Add16(u8, u8),
    DotAcc16(u8, u8),
    ClipBf16(u8),
    ClipF32(u8),
    FromFp8(u8),
    SignedNibbles(u8),
    UnsignedNibbles(u8),
    ExpandGroup(u8, u8),
    MergeOdd(u8, u8),
    ByteToBf16(u8),
    ScaleLane(u8),
    Shuffle16(u8, u8),
}

// Tensor-slot permutation modes, used in combination with CONVERT.
// These permute bytes in a full vector without changing its footprint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::tpc::native) enum Unpack {
    Half = 0x10,
    Byte = 0x12,
    Nibble = 0x16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::tpc::native) enum Pack {
    WordToHalf = 0x04,
    HalfToByte = 0x14,
    WordToByte = 0x24,
}

/// I2 + r holds a coordinate. The only scalar value read from the
/// caller is the RMSNorm epsilon. All lookup IDs are immediate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::tpc::native) enum Inst {
    Counter(u8),
    Offset(u8),
    Column(u8, u32),
    Load(u8, u8, u8),  // index, tensor, destination
    Store(u8, u8, u8), // index, tensor, source
    LoadUnpack(u8, u8, u8, Unpack),
    StorePack(u8, u8, u8, Pack),
    Epsilon(u8),
    Move(u8, u8),
    Clear(u8),
    Lookup(Table, u8, u8), // table, index, result
    Alu(u8, Math),
}

const LONG: u8 = 0x7f;
const BF16: u8 = 1;
const U16: u8 = 8;
const I16: u8 = 7;

impl Math {
    fn immediate(self) -> u32 {
        use Math::*;
        match self {
            Literal(bits) => bits,
            HighBit(_) => 0x80,
            MeanAcc(_, bits) => bits,
            DualGroup(..) | MergeOdd(..) | Group(_) => u32::MAX,
            ScaleLane(i) => 0x80 + u32::from(i),
            AddOne(_) => 1f32.to_bits(),
            Half => 0x3f00,
            PosInf => 0x7f80,
            NegInf => 0xff80,
            Neg(_) => 0x8000,
            LowClamp(..) => 0xc2af,
            HighClamp(..) => 0x42b1,
            Mac16(_, bits) => u32::from(bits),
            Shifted(_) => 0x3fc0,
            Index(_) => 0x3f47,
            AddOne16(_) => 0x3f80,
            Mantissa(_) => 0x7f,
            Underflow(..) => 0x7e80,
            _ => 0,
        }
    }

    // (opcode, A, B, type, switches). Additional sources C/D and
    // FORM_FP_NUM control bits occupy the upper part of a full word.
    fn fields(self) -> [u8; 5] {
        use Math::*;
        match self {
            // Same long-immediate MOV as Half, with a full 32-bit lane.
            Literal(_) => [8, LONG, 0, 0, 0],
            BitsAnd(a, b) => [16, a, b, 2, 0],
            BitsXor(a, b) => [17, a, b, 2, 0],
            AddWord(a, b) => [2, a, b, 2, 0],
            Zero => [8, 0x70, 0, BF16, 0],
            Copy(a) => [8, a, 0, 0, 0],
            LaneId => [8, 0x2a, 0, 0, 0],
            And32(a, b) => [16, a, 0x70 + b, 3, 0],
            Shl32(a, b) => [20, a, 0x70 + b, 3, 0],
            Xor32(a, b) => [17, a, 0x70 + b, 3, 0],
            HighBit(a) => [15, a, LONG, 3, 0],
            Or32(a, b) => [15, a, b, 2, 0],
            Widen(a) => [22, a, 0, BF16, 0],
            Narrow(a) => [22, a, BF16, 0, 0],
            SquareAcc(a) => [0, a, a, 0, 16],
            SumAcc(a, b) => [0, a, b, 0, 16],
            Add(a, b) => [2, a, b, 0, 0],
            AddOne(a) => [2, a, LONG, 0, 0],
            Mul(a, b) => [1, a, b, 0, 0],
            Mac(a, b) => [0, a, b, 0, 0],
            MeanAcc(a, _) => [0, a, LONG, 0, 0],
            Sub(a, b) => [3, a, b, 0, 0],
            DualGroup(a, perm) => [49, a, perm, 0, 1],
            Group(a) => [50, a, 0x3f, 0, 0],
            Shuffle(a, b) => [44, a, b, 0, 0],
            Class(a) => [30, a, 0, 0, 0],
            Normalize(a) => [48, a, a, 0, 0],
            Interval(a) => [47, a, 0x50, 0, 0],
            Restore(a, b) => [48, a, b, 0, 0],
            Rsqrt(a) => [52, a, a, 0, 1],
            Half | PosInf | NegInf => [8, LONG, 0, BF16, 0],
            Neg(a) => [17, a, LONG, BF16, 0],
            LowClamp(a, _) => [37, a, LONG, BF16, 0],
            HighClamp(a, _) => [38, a, LONG, BF16, 0],
            Class16(a) => [30, a, 0, BF16, 0],
            Mac16(a, _) => [0, a, LONG, BF16, 0],
            Floor(a) => [27, a, I16, BF16, 3],
            Int16(a) => [22, a, 0x40 | I16, BF16, 3],
            Exponent(a) => [20, a, 0x77, I16, 0],
            Shifted(a) | AddOne16(a) => [2, a, LONG, BF16, 0],
            Index(a) => [3, a, LONG, U16, 1],
            Scale(a, b) => [2, a, b, I16, 0],
            Exp(a) => [52, a, a, BF16, 4],
            Mantissa(a) => [16, a, LONG, U16, 0],
            Reciprocal(a, _) => [48, a, a, BF16, 0],
            Underflow(a, _) => [38, a, LONG, U16, 0],
            Mul16(a, b) => [1, a, b, BF16, 0],
            Add16(a, b) => [2, a, b, BF16, 0],
            DotAcc16(a, b) => [0, a, b, BF16, 4],
            ClipBf16(a) => [22, a, 13, BF16, 16],
            ClipF32(a) => [22, a, 13, 0, 16],
            FromFp8(a) => [22, a, BF16, 13, 0],
            SignedNibbles(a) => [22, a, 4, 9, 0],
            UnsignedNibbles(a) => [22, a, 5, 10, 0],
            ExpandGroup(a, group) => [46, a, group, 4, 0],
            MergeOdd(a, perm) => [49, a, perm, 0, 1],
            ByteToBf16(a) => [22, a, 0x40 | BF16, 4, 0],
            ScaleLane(_) => [8, LONG, 0, 4, 0],
            Shuffle16(a, b) => [44, a, b, BF16, 0],
        }
    }

    fn extra(self, d: u8) -> Option<[u8; 2]> {
        use Math::*;
        Some(match self {
            SquareAcc(a) => [0, a + 1],
            SumAcc(_, b) => [0, b],
            DualGroup(..) => [0xff, 0],
            MergeOdd(..) => [0xcc, 0],
            Normalize(a) => [a, 0x22],
            Restore(_, b) => [b, 0x62],
            LowClamp(a, b) | HighClamp(a, b) => [b, a],
            Reciprocal(_, b) => [b, 0x81],
            Underflow(_, b) => [b, d],
            _ => return None,
        })
    }
}

impl Table {
    pub(super) fn id(self) -> u32 {
        match self {
            Self::Exp => 0x8a,
            Self::Recip => 0x120,
            Self::Rsqrt0 | Self::Rsqrt12 => 1,
        }
    }
}

pub(in crate::tpc::native) type Bundle = [Option<Inst>; 4];

impl Inst {
    pub(super) fn slot(self) -> usize {
        match self {
            Self::Offset(_) => 1,
            Self::Alu(..) => 2,
            Self::Store(..) | Self::StorePack(..) => 3,
            _ => 0,
        }
    }

    pub(super) fn immediate(self) -> u32 {
        match self {
            Self::Column(_, col) => col,
            Self::Lookup(t, ..) => t.id(),
            Self::Alu(_, f) => f.immediate(),
            _ => 0,
        }
    }
}

fn load(op: u8, a: u8, d: u8, b: u32, sw: u8) -> u128 {
    (u128::from(op) << 18)
        | (u128::from(a) << 2)
        | (u128::from(d) << 10)
        | (u128::from(b) << 23)
        | (u128::from(sw) << 38)
}

impl From<Bundle> for Issue {
    fn from(bundle: Bundle) -> Self {
        use Inst::*;
        let mut memory = 31 << 18;
        let mut store = 31 << 61;
        let mut scalar = 63 << 2;
        let mut vector = 63 << 45;
        let mut extra = None;
        let mut imm = 0;
        for inst in bundle.into_iter().flatten() {
            imm |= u128::from(inst.immediate()) << 96;
            match inst {
                Counter(r) => memory = load(4, 0x60, 0x82 + r, 8, 0),
                Offset(r) => {
                    scalar = (2 << 2)
                        | (u128::from(0x70 + r) << 8)
                        | (0x42 << 15)
                        | (u128::from(0x42 + r) << 22)
                        | (2 << 29)
                        | (8 << 38);
                }
                Column(r, x) => memory = load(4, if x == 0 { 0x70 } else { LONG }, 0x82 + r, 4, 0),
                Load(r, t, d) => memory = load(17, 0x82 + r, d, u32::from(t), 0),
                LoadUnpack(r, t, d, mode) => {
                    memory = load(17, 0x82 + r, d, u32::from(t), mode as u8);
                }
                Store(r, t, v) | StorePack(r, t, v, _) => {
                    store = (u128::from(0x82 + r) << 45)
                        | (u128::from(t) << 53)
                        | (11 << 61)
                        | (u128::from(v) << 66);
                    if let StorePack(_, _, _, mode) = inst {
                        store |= (mode as u128) << 74;
                    }
                }
                Move(d, a) => memory = load(5, a, d, 0, 0),
                Clear(d) => memory = load(5, 0x70, d, 0x10, 0),
                Epsilon(d) => memory = load(5, 0x40, d, 0x20, 0),
                Lookup(t, a, d) => {
                    let op = if t == Table::Rsqrt12 { 7 } else { 9 };
                    memory = load(op, a, d, t.id(), u8::from(t.id() != 1));
                }
                Alu(d, f) => {
                    let [op, a, b, ty, sw] = f.fields();
                    vector = (u128::from(op) << 45)
                        | (u128::from(a) << 51)
                        | (u128::from(b) << 59)
                        | (u128::from(d) << 67)
                        | (u128::from(ty) << 75)
                        | (u128::from(sw) << 85);
                    extra = f.extra(d);
                }
            }
        }
        let more = u128::from(u16::from_le_bytes(extra.unwrap_or_default())) << 96;
        Self {
            alu: scalar | vector,
            mem: memory | store | more,
            imm,
            full: extra.is_some(),
        }
    }
}
