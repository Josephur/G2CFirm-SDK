// SPDX-License-Identifier: MIT OR Apache-2.0
//! Schedule independent instructions into the first available slots.
//! Track RAW, WAR and WAW hazards, including both halves of a double
//! register. Coordinates I2..I9 follow V0..V39 in the scoreboard.
use super::isa::{Bundle, Inst, Math, Table};

const COORD: u8 = 40;
const REGS: usize = 48;

fn reg(i: u8) -> u64 {
    1 << i
}

fn pair(i: u8) -> u64 {
    3 << i
}

pub(super) fn registers(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let i = mask.trailing_zeros();
        mask &= mask - 1;
        Some(i as usize)
    })
}

impl Inst {
    /// (read set, write set, minimum distance to a dependent instruction).
    /// Keep the conservative FP32 MAC/multiply and cross-group distances.
    pub(super) fn effects(self) -> (u64, u64, usize) {
        use Inst::*;
        use Math::*;
        match self {
            Counter(r) => (0, reg(COORD + r), 1),
            Offset(r) => (reg(COORD), reg(COORD + r), 1),
            Column(r, _) => (reg(COORD + r), reg(COORD + r), 1),
            Load(r, _, d) | LoadUnpack(r, _, d, _) => (reg(COORD + r), reg(d), 4),
            Store(r, _, v) | StorePack(r, _, v, _) => (reg(COORD + r) | reg(v), 0, 0),
            Move(d, a) => (reg(a), reg(d), 4),
            Clear(d) | Epsilon(d) => (0, reg(d), 4),
            Lookup(Table::Rsqrt12, a, d) => (reg(a), pair(d), 5),
            Lookup(_, a, d) => (reg(a), reg(d), 5),
            Alu(d, f) => {
                let src = match f {
                    Literal(_) | Zero | Half | PosInf | NegInf | LaneId | ScaleLane(_) => 0,
                    Widen(a) | Interval(a) | FromFp8(a) | SignedNibbles(a) | UnsignedNibbles(a) => {
                        return (reg(a), pair(d), 4);
                    }
                    SumAcc(a, b) => return (pair(a) | reg(b) | pair(d), pair(d), 6),
                    SquareAcc(a) => return (pair(a) | pair(d), pair(d), 6),
                    DotAcc16(a, b) => return (reg(a) | reg(b) | pair(d), pair(d), 6),
                    Narrow(a) | ClipBf16(a) => pair(a),
                    ClipF32(a) => 15 << a,
                    Copy(a)
                    | ByteToBf16(a)
                    | And32(a, _)
                    | Shl32(a, _)
                    | Xor32(a, _)
                    | HighBit(a)
                    | AddOne(a)
                    | DualGroup(a, _)
                    | Group(a)
                    | Class(a)
                    | Normalize(a)
                    | Neg(a)
                    | Class16(a)
                    | Floor(a)
                    | Int16(a)
                    | Exponent(a)
                    | Shifted(a)
                    | Index(a)
                    | AddOne16(a)
                    | Mantissa(a) => reg(a),
                    BitsAnd(a, b)
                    | BitsXor(a, b)
                    | AddWord(a, b)
                    | Or32(a, b)
                    | Add16(a, b)
                    | Add(a, b)
                    | Mul(a, b)
                    | Sub(a, b)
                    | Restore(a, b)
                    | LowClamp(a, b)
                    | HighClamp(a, b)
                    | Scale(a, b)
                    | Reciprocal(a, b)
                    | Mul16(a, b) => reg(a) | reg(b),
                    Shuffle(a, b) | Shuffle16(a, b) | Underflow(a, b) | Mac(a, b) => {
                        reg(a) | reg(b) | reg(d)
                    }
                    MergeOdd(a, _) | ExpandGroup(a, _) => reg(a) | reg(d),
                    MeanAcc(a, _) | Mac16(a, _) | Rsqrt(a) | Exp(a) => reg(a) | reg(d),
                };
                let latency = match f {
                    DualGroup(..) | MergeOdd(..) => 7,
                    Mac(..) | MeanAcc(..) | Mul(..) | Mac16(..) | Mul16(..) => 6,
                    Group(_) | Shuffle(..) | Shuffle16(..) | ExpandGroup(..) => 5,
                    _ => 4,
                };
                (src, reg(d), latency)
            }
        }
    }
}

// The forwarding distances below are specific to the matched producer,
// consumer and operand. A BF16 multiply feeding another multiply needs
// all six cycles, even though its result can feed ST_TNSR in one.
#[derive(Clone, Copy, Default)]
pub(super) struct Producer {
    pub at: usize,
    pub op: Option<Inst>,
}

impl Producer {
    pub(super) fn ready(self, next: Inst) -> usize {
        use Inst::*;
        use Math::*;
        let Some(prev) = self.op else {
            return 0;
        };
        self.at
            + match (prev, next) {
                (Alu(_, Add(..) | Mul16(..) | Narrow(_)), Store(..)) => 1,
                (Alu(d, SumAcc(..)), Alu(e, SumAcc(..)))
                | (Alu(d, SquareAcc(_)), Alu(e, SquareAcc(_)))
                    if d == e =>
                {
                    4
                }
                (Alu(d, Mac16(..)), Alu(e, Mac16(a, _))) if d == e && d != a => 4,
                (Alu(d, Scale(..)), Alu(e, Exp(a))) | (Alu(d, Restore(..)), Alu(e, Rsqrt(a)))
                    if d == e && d != a =>
                {
                    1
                }
                _ => prev.effects().2,
            }
    }
}

pub(in crate::tpc::native) struct Schedule {
    pub slots: Vec<Bundle>,
    ready: [Producer; REGS],
    free: [usize; REGS],
    first: usize,
    lookups: Vec<usize>,
}

impl Schedule {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            ready: [Producer::default(); REGS],
            free: [0; REGS],
            first: 0,
            lookups: Vec::new(),
        }
    }

    pub fn push(&mut self, op: Inst) {
        let (read, write, _) = op.effects();
        let mut at = self.first;
        for i in registers(read | write) {
            at = at.max(self.ready[i].ready(op));
        }
        for i in registers(write) {
            at = at.max(self.free[i]);
        }
        let imm = op.immediate();
        loop {
            if matches!(op, Inst::Lookup(..)) && self.lookups.iter().any(|t| t.abs_diff(at) < 2) {
                at += 1;
                continue;
            }
            let Some(slot) = self.slots.get(at) else {
                break;
            };
            if slot[op.slot()].is_none()
                && (imm == 0
                    || slot
                        .iter()
                        .flatten()
                        .all(|v| v.immediate() == 0 || v.immediate() == imm))
            {
                break;
            }
            at += 1;
        }
        if at >= self.slots.len() {
            self.slots.resize(at + 1, [None; 4]);
        }
        self.slots[at][op.slot()] = Some(op);
        for i in registers(read) {
            self.free[i] = self.free[i].max(at + 1);
        }
        for i in registers(write) {
            self.ready[i] = Producer { at, op: Some(op) };
        }
        if matches!(op, Inst::Lookup(..)) {
            self.lookups.push(at);
        }
    }

    /// Keep the first coordinate and tensor load together in a packed word.
    pub fn begin(&mut self, dest: u8) {
        self.begin_load(Inst::Load(0, 0, dest));
    }

    pub fn begin_load(&mut self, op: Inst) {
        self.push(Inst::Counter(0));
        self.push(op);
        self.first = 2;
    }

    pub fn alu(&mut self, d: u8, f: Math) {
        self.push(Inst::Alu(d, f));
    }

    /// Close the issue window before reassigning a complete scratch bank.
    /// The next operation cannot be moved back into this phase.
    pub fn finish_phase(&mut self) {
        self.first = self.slots.len() + 6;
    }
}
