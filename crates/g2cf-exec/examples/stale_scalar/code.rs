// SPDX-License-Identifier: MIT OR Apache-2.0
//! Probe kernels. Every address a probe can use, old or new, is a filled
//! place in the first KiB of both local memories.
use g2cf_exec::{
    kernel::Kernel,
    packets::PacketError,
    tpc::{
        Authenticated, Element, KERNEL_BYTES, KernelSpec, Operand, StaleAddress, Tensor,
        native::{Plan, Pointwise},
    },
};
use g2cf_proto::crypto::sha384;
use std::path::Path;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub const LANES: usize = 64;
pub const TPCS: usize = 24;
/// Input vectors per TPC, stored at 0x000, 0x100, 0x200 and 0x300. One
/// more input vector holds NEW in every lane, for the load from global memory.
pub const FILLS: usize = 4;
/// Output vectors per case.
pub const ROWS: usize = 3;
/// The tested register holds OLD before the write and NEW after it.
pub const OLD: u32 = 0x100;
pub const NEW: u32 = 0x200;
/// Scalar memory at OLD and NEW.
pub const SCALARS: [u32; 2] = [0x0a11, 0x0b22];
pub const DATA: u32 = 0x5a5a;
pub const UNSET: u32 = 0xeeee;

const SRF: u32 = 0x40;
const IRF: u32 = 0x80;
const ADDRESS: u32 = 0xa0;
const SMALL: u32 = 0x70;
const LONG: u32 = 0x7f;
const I32: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Writer {
    LoadMovF32,
    LoadMovI32,
    /// From this scalar register.
    LoadMovFrom(u8),
    LoadMovImm,
    /// The constant 0 in the source field, so the new address is 0.
    LoadMovZero,
    /// Predicate register set.
    LoadMovTaken,
    /// Predicate register clear, so the old value is the right one.
    LoadMovSkipped,
    LoadLocal,
    LoadLocalFrom,
    LoadGlobal,
    /// The auto-increment of a load or store through the register.
    LoadVectorInc,
    StoreVectorInc,
    ScalarMov,
    ScalarMovImm,
    ScalarAdd,
    ScalarFromIndex,
    ScalarMul,
    ScalarMax,
    ScalarOr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reader {
    /// Whole vector, then increment by this many vectors.
    LoadVector(u8),
    LoadVectorLow(u8),
    LoadVectorHigh(u8),
    StoreVector(u8),
    StoreVectorLow(u8),
    StoreVectorHigh(u8),
    /// The same with a predicate register that is set.
    LoadVectorTaken(u8),
    StoreVectorTaken(u8),
    /// A mask load, seen through the register that it increments.
    LoadMask(u8),
    LoadScalar,
    StoreScalar,
    StoreScalarData,
    LoadMovVector,
    LoadMovScalar,
    ScalarMov,
    ScalarAdd,
    VectorMov,
    VectorAdd,
    LoadIndex,
    ScalarIndex,
    StoreIndex,
}

/// Where the two instructions stand. All but the first use no gap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// Two full words with this many empty ones between.
    Gap(u8),
    /// The two halves of one compressed word.
    LowHigh,
    HighFull,
    FullLow,
    HighLow,
    /// Last and first instruction of a loop body.
    BackEdge,
    /// Last instruction of a loop body and the one behind the loop, which
    /// makes this many passes.
    LoopExit(u8),
    /// A LOOP between them, the reader in its delay slot.
    AcrossLoop,
    /// The writer in the delay slot, the reader first in the body.
    DelaySlot,
    /// The writer in the word of a taken jump, then the empty delay slot,
    /// then the reader at the target.
    Jump,
}

/// An operation of the load or store slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Vector,
    Scalar,
    Index,
    Tensor,
    /// Load slot only.
    MoveScalar,
    MoveVector,
    MovePredicate,
    MoveMask,
    /// From a vector register with the number of the tested register.
    CopyVector,
    /// Store slot only.
    Address,
    Global,
}

/// The first source of an [`Op`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Imm,
    Other,
    Tested,
}

/// Unrelated work in another slot of the same words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Beside {
    Nothing,
    ScalarWriter,
    ScalarReader,
    ScalarBoth,
    VectorWriter,
    VectorReader,
    VectorBoth,
    /// A store beside a load that reads, or a load beside a store.
    MemoryReader,
    /// Beside the write, this operation in the slot of the reader.
    Own(Op, Source),
    /// Before the write, a plain access through the tested register in the
    /// slot of the reader, or one with an increment of two vectors.
    Prior,
    PriorInc,
    /// In the slot of the reader, between the write and the reader.
    Between(Op, Source),
    /// In the word of the write, an unrelated write of a scalar register by
    /// the other memory slot, alone or beside the plain access.
    Path,
    PathOwn,
    /// The same two in the word between the write and the reader.
    BetweenPath,
    BetweenPathOwn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Case {
    pub writer: Writer,
    pub reader: Reader,
    pub reg: u32,
    pub place: Place,
    pub beside: Beside,
}

/// One instruction in four slots.
#[derive(Clone, Copy)]
struct Inst {
    load: u128,
    scalar: u128,
    vector: u128,
    store: u128,
    imm: u32,
}

const NOP: Inst = Inst {
    load: 31 << 18,
    scalar: 63 << 2,
    vector: 63 << 45,
    store: 31 << 61,
    imm: 0,
};

fn load(op: u32, src: u32, dst: u32, b: u32) -> Inst {
    Inst {
        load: u128::from(op << 18 | src << 2 | dst << 10) | u128::from(b) << 23,
        ..NOP
    }
}
fn store(op: u32, a: u32, b: u32, c: u32) -> Inst {
    let f = |v: u32, at: u32| u128::from(v) << at;
    Inst {
        store: f(op, 61) | f(a, 45) | f(b, 53) | f(c, 66),
        ..NOP
    }
}
fn scalar(op: u32, a: u32, b: u32, d: u32, ty: u32, switches: u32) -> Inst {
    let f = |v: u32, at: u32| u128::from(v) << at;
    Inst {
        scalar: f(op, 2) | f(a, 8) | f(b, 15) | f(d, 22) | f(ty, 29) | f(switches, 38),
        ..NOP
    }
}
fn vector(op: u32, a: u32, b: u32, d: u32) -> Inst {
    let f = |v: u32, at: u32| u128::from(v) << at;
    Inst {
        vector: f(op, 45) | f(a, 51) | f(b, 59) | f(d, 67) | f(I32, 75),
        ..NOP
    }
}

impl Inst {
    fn with(self, o: Self) -> Self {
        let pick = |a, b, none| {
            assert!(a == none || b == none);
            if a == none { b } else { a }
        };
        Self {
            load: pick(self.load, o.load, NOP.load),
            scalar: pick(self.scalar, o.scalar, NOP.scalar),
            vector: pick(self.vector, o.vector, NOP.vector),
            store: pick(self.store, o.store, NOP.store),
            imm: pick(self.imm.into(), o.imm.into(), 0) as u32,
        }
    }
    fn imm(mut self, v: u32) -> Self {
        self.imm = v;
        self
    }
    fn full(self) -> [u128; 2] {
        [
            self.scalar | self.vector | u128::from(self.imm) << 96,
            self.load | self.store,
        ]
    }
    fn half(self) -> u128 {
        let imm = u128::from(self.imm) << 96;
        if (self.scalar, self.vector) == (NOP.scalar, NOP.vector) {
            self.load | self.store | imm | 3
        } else {
            assert_eq!((self.load, self.store), (NOP.load, NOP.store));
            self.scalar | self.vector | imm | 1
        }
    }
}

/// Move a constant through the load unit.
fn set(dst: u32, v: u32) -> Inst {
    load(5, LONG, dst, I32 << 4).imm(v)
}
fn broadcast(dst: u32, reg: u32) -> Inst {
    load(5, SRF + reg, dst, I32 << 4)
}
/// Set dimension 1 of an index register.
fn index(dst: u32, v: u32) -> Inst {
    load(4, LONG, IRF + dst, 1 << 3).imm(v)
}

/// Post-increment by 0, 1, 2 or 4 vectors of 256 bytes.
fn increment(mut i: Inst, vectors: u8) -> Inst {
    let code = u128::from([0u8, 1, 2, 0, 3][usize::from(vectors)]);
    if i.load == NOP.load {
        i.store |= code << 74;
    } else {
        i.load |= code << 38;
    }
    i
}

struct Text(Vec<u8>);
impl Text {
    fn word(&mut self, w: [u128; 2]) {
        self.0.extend(w[0].to_le_bytes());
        self.0.extend(w[1].to_le_bytes());
    }
    fn push(&mut self, i: Inst) {
        self.word(i.full());
    }
    fn pair(&mut self, a: Inst, b: Inst) {
        self.word([a.half(), b.half()]);
    }
    /// Longer than any latency of the scalar, vector or local paths used.
    fn wait(&mut self) {
        for _ in 0..4 {
            self.pair(NOP, NOP);
        }
    }
    /// `loop 0, count, 1, <` over the words behind its delay slot.
    fn repeat(&mut self, count: u32, body: usize) {
        let target = (body as u128 + 1) * 32;
        self.word([
            0x7041_0088 | u128::from(count) << 38 | target << 70,
            1 | 2 << 32,
        ]);
    }
}

const FILLED: u32 = 20; // V20..V23 keep the four input vectors.

impl Case {
    /// Work registers that cannot be the tested one.
    fn others(self) -> [u32; 4] {
        let from = match self.writer {
            Writer::LoadMovFrom(r) => r.into(),
            _ => 24,
        };
        let mut free = std::iter::once(from)
            .chain((24..32).filter(move |&r| r != from))
            .filter(|&r| r != self.reg);
        std::array::from_fn(|_| free.next().unwrap())
    }

    fn write(self) -> Inst {
        let [source, _, _, spare] = self.others();
        let (d, s) = (SRF + self.reg, SRF + source);
        let predicated = |p: u32| {
            let mut i = load(5, s, d, I32 << 4);
            i.load |= u128::from(p) << 33;
            i
        };
        match self.writer {
            Writer::LoadMovF32 => load(5, s, d, 0),
            Writer::LoadMovI32 | Writer::LoadMovFrom(_) => load(5, s, d, I32 << 4),
            Writer::LoadMovZero => load(5, SMALL, d, I32 << 4),
            Writer::LoadLocalFrom => load(11, SRF + spare, d, 0),
            Writer::LoadGlobal => load(12, ADDRESS, d, 0),
            Writer::LoadVectorInc => increment(load(14, d, 8, 0), 1),
            Writer::StoreVectorInc => increment(store(7, d, 0, FILLED + 1), 1),
            Writer::LoadMovImm => set(d, NEW),
            Writer::LoadMovTaken => predicated(1),
            Writer::LoadMovSkipped => predicated(2),
            Writer::LoadLocal => load(11, LONG, d, 0).imm(0x300),
            Writer::ScalarMov => scalar(8, source, 0, self.reg, I32, 0),
            Writer::ScalarMovImm => scalar(8, LONG, 0, self.reg, I32, 0).imm(NEW),
            Writer::ScalarAdd => scalar(2, source, SMALL, self.reg, I32, 0),
            Writer::ScalarMul => scalar(1, source, SMALL + 1, self.reg, I32, 0),
            Writer::ScalarMax => scalar(5, source, SMALL, self.reg, I32, 0),
            Writer::ScalarOr => scalar(0xf, source, SMALL, self.reg, I32, 0),
            Writer::ScalarFromIndex => scalar(0x26, 0x44, 0, self.reg, 0, 1),
        }
    }

    fn read(self) -> Inst {
        let [_, result, data, _] = self.others();
        let r = SRF + self.reg;
        let pattern = FILLED + 3;
        match self.reader {
            Reader::LoadVector(n) => increment(load(14, r, 4, 0), n),
            Reader::LoadVectorLow(n) => increment(load(15, r, 4, 0), n),
            Reader::LoadVectorHigh(n) => increment(load(16, r, 4, 0), n),
            Reader::StoreVector(n) => increment(store(7, r, 0, pattern), n),
            Reader::StoreVectorLow(n) => increment(store(8, r, 0, pattern), n),
            Reader::StoreVectorHigh(n) => increment(store(9, r, 0, pattern), n),
            Reader::LoadVectorTaken(n) => {
                let mut i = increment(load(14, r, 4, 0), n);
                i.load |= 1 << 33;
                i
            }
            Reader::StoreVectorTaken(n) => {
                let mut i = increment(store(7, r, 0, pattern), n);
                i.store |= 1 << 33;
                i
            }
            Reader::LoadMask(n) => increment(load(14, r, 0xf3, 0), n),
            Reader::LoadScalar => load(11, r, SRF + result, 0),
            Reader::StoreScalar => store(5, r, 0, SRF + data),
            Reader::StoreScalarData => store(5, LONG, 0, r).imm(0),
            Reader::LoadMovVector => broadcast(4, self.reg),
            Reader::LoadMovScalar => load(5, r, SRF + result, I32 << 4),
            Reader::ScalarMov => scalar(8, self.reg, 0, result, I32, 0),
            Reader::ScalarAdd => scalar(2, self.reg, SMALL, result, I32, 0),
            Reader::VectorMov => vector(8, r, 0, 4),
            // V7 holds zero.
            Reader::VectorAdd => vector(2, 7, r, 4),
            Reader::LoadIndex => load(4, r, IRF + 3, 1 << 3),
            Reader::ScalarIndex => scalar(0x27, self.reg, 0, 0x43, I32, 1 << 3),
            Reader::StoreIndex => store(4, r, 1 << 3, IRF + 3),
        }
    }

    /// An operation that changes nothing that the case collects.
    fn own(self, op: Op, from: Source, stores: bool) -> Inst {
        let [source, _, _, spare] = self.others();
        let tested = from == Source::Tested;
        let (a, imm) = match from {
            Source::Imm => (LONG, 0x300),
            Source::Other => (SRF + spare, 0),
            Source::Tested => (SRF + self.reg, 0),
        };
        // I3 is a copy of I0 here.
        let i = IRF + if tested { 3 } else { 0 };
        let inst = match (op, stores) {
            (Op::Vector, false) => load(14, a, 9, 0),
            (Op::Scalar, false) => load(11, a, SRF + 29, 0),
            (Op::Index, false) => load(4, a, IRF + 2, 1 << 3),
            (Op::MoveScalar, _) => load(5, a, SRF + 29, I32 << 4),
            (Op::MoveVector, _) => load(5, a, 9, I32 << 4),
            (Op::MovePredicate, _) => load(5, a, 0xe3, 0),
            (Op::MoveMask, _) => load(5, a, 0xf3, 8),
            (Op::CopyVector, _) => return load(5, self.reg, 9, 0),
            (Op::Tensor, false) => return load(17, i, 9, 0),
            // The content that the place already has.
            (Op::Vector, true) => store(7, a, 0, FILLED + if tested { 1 } else { 3 }),
            (Op::Scalar, true) => store(5, a, 0, SRF + if tested { 30 } else { source }),
            (Op::Index, true) => store(4, a, 1 << 3, IRF + 2),
            (Op::Tensor, true) => return store(11, i, 1, 9),
            // The word that the input already has there.
            (Op::Global, _) => {
                let from = if tested { 3 } else { 0 };
                return store(6, ADDRESS + from, 0, SRF + source);
            }
            (Op::Address, _) => return store(0, i, 0, ADDRESS + 1),
        };
        inst.imm(imm)
    }

    fn emit(self, t: &mut Text, row: u32) {
        let [source, result, data, spare] = self.others();
        t.push(set(SRF + 30, SCALARS[0]));
        t.push(set(SRF + self.reg, OLD));
        t.push(set(SRF + source, NEW));
        t.push(set(SRF + result, UNSET));
        t.push(set(SRF + data, DATA));
        t.push(set(SRF + spare, 0x300));
        t.push(set(4, UNSET));
        t.push(set(6, UNSET));
        // A tensor access beside the write stays inside its tensor. The
        // output that it writes is replaced at the end of the case.
        let stores = self.read().load == NOP.load;
        t.push(index(0, if stores { row * ROWS as u32 } else { 0 }));
        t.wait();
        if let Beside::Own(Op::Tensor | Op::Address, _) = self.beside {
            t.push(load(5, IRF, IRF + 3, 31 << 2));
        } else {
            t.push(index(3, UNSET));
        }
        t.wait();

        let (mut w, mut r) = (self.write(), self.read());
        let add = scalar(2, 23, SMALL, 22, I32, 0);
        let sum = vector(2, 7, 7, 9);
        use Beside::*;
        if matches!(self.beside, ScalarWriter | ScalarBoth) {
            w = w.with(add);
        }
        if matches!(self.beside, ScalarReader | ScalarBoth) {
            r = r.with(add);
        }
        if matches!(self.beside, VectorWriter | VectorBoth) {
            w = w.with(sum);
        }
        if matches!(self.beside, VectorReader | VectorBoth) {
            r = r.with(sum);
        }
        let plain = self.own(Op::Vector, Source::Tested, stores);
        let path = if stores {
            self.own(Op::MoveScalar, Source::Other, stores)
        } else {
            increment(self.own(Op::Vector, Source::Other, true), 1)
        };
        match self.beside {
            Own(op, from) => w = w.with(self.own(op, from, stores)),
            PathOwn => w = w.with(path).with(plain),
            Path => w = w.with(path),
            Prior => t.push(plain),
            PriorInc => t.push(increment(plain, 2)),
            _ => {}
        }
        let middle = match self.beside {
            Between(op, from) => self.own(op, from, stores),
            BetweenPath => path,
            BetweenPathOwn => path.with(plain),
            _ => NOP,
        };
        if self.beside == MemoryReader {
            r = r.with(if stores {
                load(14, LONG, 9, 0).imm(0x300)
            } else {
                store(7, LONG, 0, FILLED + 3).imm(0x300)
            });
        }
        match self.place {
            Place::Gap(n) => {
                t.push(w);
                (0..n).for_each(|_| t.push(middle));
                t.push(r);
            }
            Place::LowHigh => t.pair(w, r),
            Place::HighFull => {
                t.pair(NOP, w);
                t.push(r);
            }
            Place::FullLow => {
                t.push(w);
                t.pair(r, NOP);
            }
            Place::HighLow => {
                t.pair(NOP, w);
                t.pair(r, NOP);
            }
            Place::BackEdge => {
                t.repeat(2, 6);
                t.push(NOP);
                t.push(r);
                (0..4).for_each(|_| t.push(NOP));
                t.push(w);
            }
            Place::LoopExit(n) => {
                t.repeat(n.into(), 6);
                (0..6).for_each(|_| t.push(NOP));
                t.push(w);
                t.push(r);
            }
            Place::AcrossLoop => {
                t.push(w);
                t.repeat(2, 6);
                t.push(r);
                (0..6).for_each(|_| t.push(NOP));
            }
            Place::DelaySlot => {
                t.repeat(1, 6);
                t.push(w);
                t.push(r);
                (0..5).for_each(|_| t.push(NOP));
            }
            Place::Jump => {
                let jump = scalar(0x24, LONG, 0, 0, 0, 0);
                assert_eq!(w.imm, 0);
                t.push(Inst {
                    scalar: jump.scalar,
                    imm: 128,
                    ..w
                });
                (0..3).for_each(|_| t.push(NOP));
                t.push(r);
            }
        }
        t.wait();

        // Collect what the reader produced in V4 and V6.
        match self.reader {
            Reader::LoadVector(_)
            | Reader::LoadVectorLow(_)
            | Reader::LoadVectorHigh(_)
            | Reader::LoadVectorTaken(_)
            | Reader::LoadMovVector
            | Reader::VectorMov
            | Reader::VectorAdd => {}
            Reader::LoadMask(_) => t.push(broadcast(4, self.reg)),
            Reader::StoreVector(_)
            | Reader::StoreVectorLow(_)
            | Reader::StoreVectorHigh(_)
            | Reader::StoreVectorTaken(_) => {
                t.push(load(14, LONG, 4, 0).imm(OLD));
                t.push(load(14, LONG, 6, 0).imm(NEW));
                t.wait();
                t.push(store(7, LONG, 0, FILLED).imm(0));
                t.push(store(7, LONG, 0, FILLED + 1).imm(OLD));
                t.push(store(7, LONG, 0, FILLED + 2).imm(NEW));
                t.push(store(7, LONG, 0, FILLED + 3).imm(0x300));
            }
            Reader::StoreScalar => {
                t.push(load(11, LONG, SRF + result, 0).imm(OLD));
                t.push(load(11, LONG, SRF + spare, 0).imm(NEW));
                t.wait();
                t.push(broadcast(4, result));
                t.push(broadcast(6, spare));
                for (at, v) in [(OLD, SCALARS[0]), (NEW, SCALARS[1])] {
                    t.push(set(SRF + result, v));
                    t.wait();
                    t.push(store(5, LONG, 0, SRF + result).imm(at));
                }
            }
            Reader::StoreScalarData => {
                t.push(load(11, LONG, SRF + result, 0).imm(0));
                t.wait();
                t.push(broadcast(4, result));
            }
            Reader::LoadIndex | Reader::ScalarIndex | Reader::StoreIndex => {
                t.push(scalar(0x26, 0x43, 0, result, 0, 1));
                t.wait();
                t.push(broadcast(4, result));
            }
            _ => t.push(broadcast(4, result)),
        }
        t.push(broadcast(5, self.reg));
        for (i, v) in [4, 6, 5].into_iter().enumerate() {
            t.push(index(0, row * ROWS as u32 + i as u32));
            t.wait();
            t.push(store(11, IRF, 1, v));
        }
    }

    /// The first two output vectors if the reader saw `value`.
    pub fn result(self, value: u32, fills: &[[u32; LANES]]) -> [[u32; LANES]; 2] {
        let at = value as usize >> 8;
        let half = |low: bool, new: &[u32; LANES], old: &[u32; LANES]| {
            std::array::from_fn(|i| {
                if (i < LANES / 2) == low {
                    new[i]
                } else {
                    old[i]
                }
            })
        };
        let rest = [UNSET; LANES];
        let stored = |v: [u32; LANES]| {
            let mut m = [fills[1], fills[2]];
            // The access beside the write repeats at the new address.
            if let (Place::LoopExit(2..), Beside::Own(..)) = (self.place, self.beside) {
                m[1] = fills[1];
            }
            if self.place == Place::BackEdge {
                m[0] = v;
            }
            if let 1 | 2 = at {
                m[at - 1] = v;
            }
            m
        };
        match self.reader {
            Reader::LoadVector(_) | Reader::LoadVectorTaken(_) => [fills[at], rest],
            Reader::LoadMask(_) => [[value + self.step(); LANES], rest],
            Reader::LoadVectorLow(_) => [half(true, &fills[at], &rest), rest],
            Reader::LoadVectorHigh(_) => [half(false, &fills[at], &rest), rest],
            Reader::StoreVector(_) | Reader::StoreVectorTaken(_) => stored(fills[3]),
            Reader::StoreVectorLow(_) => stored(half(true, &fills[3], &fills[at])),
            Reader::StoreVectorHigh(_) => stored(half(false, &fills[3], &fills[at])),
            Reader::LoadScalar => [[SCALARS[at - 1]; LANES], rest],
            Reader::StoreScalar => {
                let mut m = SCALARS;
                m[at - 1] = DATA;
                m.map(|v| [v; LANES])
            }
            _ => [[value; LANES], rest],
        }
    }

    /// The register behind the write. The skipped write changes nothing.
    pub fn written(self) -> u32 {
        match self.writer {
            Writer::LoadMovZero => 0,
            Writer::LoadMovSkipped => OLD,
            _ => NEW,
        }
    }

    /// The register without the write. The second pass of a loop starts
    /// from the increment of the first. A skipped write is shown by the
    /// value that it would have written.
    pub fn kept(self) -> u32 {
        match (self.writer, self.place, self.step()) {
            (Writer::LoadMovSkipped, ..) => NEW,
            (_, Place::BackEdge, 0x200) => 0x300,
            _ if self.beside == Beside::PriorInc => 0x300,
            _ => OLD,
        }
    }

    /// Bytes that the reader adds to the register.
    pub fn step(self) -> u32 {
        match self.reader {
            Reader::LoadVector(n)
            | Reader::LoadVectorLow(n)
            | Reader::LoadVectorHigh(n)
            | Reader::StoreVector(n)
            | Reader::StoreVectorLow(n)
            | Reader::StoreVectorHigh(n)
            | Reader::LoadVectorTaken(n)
            | Reader::StoreVectorTaken(n)
            | Reader::LoadMask(n) => u32::from(n) * 0x100,
            _ => 0,
        }
    }

    /// Scalar-unit readers see any register late, S0 no more than others.
    /// The compiler keeps them apart. This many instructions are enough for
    /// every one of them.
    pub fn settles(self) -> Option<u8> {
        matches!(
            self.reader,
            Reader::LoadScalar
                | Reader::StoreScalar
                | Reader::StoreScalarData
                | Reader::LoadMovScalar
                | Reader::ScalarMov
                | Reader::ScalarAdd
                | Reader::LoadIndex
                | Reader::ScalarIndex
                | Reader::StoreIndex
        )
        .then_some(6)
    }

    /// A pair that is refused because the text does not show whether the
    /// predicate is set or how many passes the loop makes.
    pub fn undecided(self) -> bool {
        self.writer == Writer::LoadMovSkipped || matches!(self.place, Place::LoopExit(2..))
    }

    pub fn label(self) -> String {
        let place = match self.place {
            Place::Gap(n) => format!("gap{n}"),
            p => format!("{p:?}"),
        };
        format!(
            "{:?},{:?},S{},{place},{:?}",
            self.writer, self.reader, self.reg, self.beside
        )
    }
}

pub fn cases() -> Vec<Case> {
    use Reader as R;
    use Writer as W;
    let mut out = Vec::new();
    let mut add = |writer, reader, reg, place, beside| {
        out.push(Case {
            writer,
            reader,
            reg,
            place,
            beside,
        });
    };
    let plain = |n| [R::LoadVector(n), R::StoreVector(n)];
    let halves = |n| {
        [
            R::LoadVectorLow(n),
            R::LoadVectorHigh(n),
            R::StoreVectorLow(n),
            R::StoreVectorHigh(n),
        ]
    };
    let addresses: Vec<_> = [plain(0), plain(1), plain(2), plain(4)]
        .into_iter()
        .flatten()
        .chain(halves(0))
        .chain(halves(1))
        .collect();
    let vector = [R::LoadMovVector, R::VectorMov, R::VectorAdd];
    let scalar = [
        R::LoadScalar,
        R::StoreScalar,
        R::StoreScalarData,
        R::LoadMovScalar,
        R::ScalarMov,
        R::ScalarAdd,
        R::LoadIndex,
        R::ScalarIndex,
        R::StoreIndex,
    ];
    let none = Beside::Nothing;
    // Every kind of write before every kind of read, on S0 and S3.
    for writer in [
        W::LoadMovF32,
        W::LoadMovI32,
        W::LoadMovImm,
        W::LoadMovZero,
        W::LoadMovTaken,
        W::LoadMovSkipped,
        W::LoadLocal,
        W::LoadLocalFrom,
        W::LoadGlobal,
        W::LoadVectorInc,
        W::StoreVectorInc,
        W::ScalarMov,
        W::ScalarMovImm,
        W::ScalarAdd,
        W::ScalarFromIndex,
    ] {
        for reg in [0, 3] {
            for &reader in addresses.iter().chain(&vector) {
                for gap in [0, 1] {
                    add(writer, reader, reg, Place::Gap(gap), none);
                }
            }
            if writer != W::LoadMovZero {
                for reader in scalar {
                    for gap in [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12] {
                        add(writer, reader, reg, Place::Gap(gap), none);
                    }
                }
            }
        }
    }
    let direct = [plain(0), plain(1)].concat();
    for &reader in &direct {
        for reg in (0..32).filter(|r| ![0, 3].contains(r)) {
            add(W::LoadMovI32, reader, reg, Place::Gap(0), none);
        }
        for from in 1..32 {
            add(W::LoadMovFrom(from), reader, 0, Place::Gap(0), none);
        }
        for beside in [
            Beside::ScalarWriter,
            Beside::ScalarReader,
            Beside::ScalarBoth,
            Beside::VectorWriter,
            Beside::VectorReader,
            Beside::VectorBoth,
            Beside::MemoryReader,
        ] {
            for reg in [0, 3] {
                add(W::LoadMovI32, reader, reg, Place::Gap(0), beside);
            }
        }
    }
    let more = [
        R::LoadVectorTaken(0),
        R::LoadVectorTaken(1),
        R::StoreVectorTaken(0),
        R::StoreVectorTaken(1),
        R::LoadMask(0),
        R::LoadMask(1),
    ];
    for writer in [W::LoadMovI32, W::LoadMovImm, W::StoreVectorInc] {
        for reader in more {
            for reg in [0, 3] {
                add(writer, reader, reg, Place::Gap(0), none);
            }
        }
    }
    for reader in [plain(0), plain(1), plain(2)].concat() {
        for reg in [0, 3] {
            for place in [
                Place::Gap(2),
                Place::LowHigh,
                Place::HighFull,
                Place::FullLow,
                Place::HighLow,
                Place::LoopExit(1),
                Place::LoopExit(2),
                Place::LoopExit(3),
                Place::AcrossLoop,
                Place::DelaySlot,
                Place::Jump,
            ] {
                add(W::LoadMovI32, reader, reg, place, none);
                if place != Place::Jump {
                    add(W::LoadMovImm, reader, reg, place, none);
                }
            }
            // One vector of increment would hide the difference.
            if !plain(1).contains(&reader) {
                add(W::LoadMovI32, reader, reg, Place::BackEdge, none);
                add(W::LoadMovImm, reader, reg, Place::BackEdge, none);
            }
        }
    }
    // What the slot of the reader did beside the write.
    use Source::{Imm, Other, Tested};
    for (writers, reader) in [
        (
            &[W::StoreVectorInc, W::ScalarMov, W::ScalarAdd][..],
            R::LoadVector as fn(u8) -> R,
        ),
        (
            &[W::LoadMovI32, W::LoadVectorInc, W::ScalarMov, W::ScalarAdd],
            R::StoreVector,
        ),
    ] {
        let stores = reader(1) == R::StoreVector(1);
        let mut own: Vec<_> = [Op::Vector, Op::Scalar, Op::Index]
            .into_iter()
            .chain(
                [
                    Op::MoveScalar,
                    Op::MoveVector,
                    Op::MovePredicate,
                    Op::MoveMask,
                ]
                .into_iter()
                .filter(|_| !stores),
            )
            .flat_map(|op| [Imm, Other, Tested].map(|from| Beside::Own(op, from)))
            .collect();
        own.push(Beside::Own(Op::Tensor, Other));
        own.push(Beside::Own(
            if stores { Op::Address } else { Op::CopyVector },
            Other,
        ));
        if stores {
            own.push(Beside::Own(Op::Global, Other));
        }
        for &writer in writers {
            for reg in [0, 3, 17] {
                for &beside in &own {
                    for n in [0, 1, 2] {
                        add(writer, reader(n), reg, Place::Gap(0), beside);
                    }
                    add(writer, reader(1), reg, Place::Gap(1), beside);
                }
                if reg == 3 {
                    for n in [0, 1, 2] {
                        add(
                            writer,
                            reader(n),
                            reg,
                            Place::Gap(0),
                            Beside::Own(Op::Tensor, Tested),
                        );
                        if stores {
                            let address = Beside::Own(Op::Address, Tested);
                            add(writer, reader(n), reg, Place::Gap(0), address);
                            let global = Beside::Own(Op::Global, Tested);
                            add(writer, reader(n), reg, Place::Gap(0), global);
                        }
                    }
                }
                for n in [0, 1, 4] {
                    for gap in [0, 1] {
                        add(writer, reader(n), reg, Place::Gap(gap), Beside::Prior);
                        // An increment that writes would start from there.
                        if !matches!(writer, W::LoadVectorInc | W::StoreVectorInc) {
                            add(writer, reader(n), reg, Place::Gap(gap), Beside::PriorInc);
                        }
                    }
                    let mut between = vec![
                        Beside::Between(Op::Vector, Tested),
                        Beside::BetweenPath,
                        Beside::BetweenPathOwn,
                    ];
                    if !stores {
                        between.push(Beside::Between(Op::MoveScalar, Other));
                        between.push(Beside::Between(Op::MoveScalar, Imm));
                        between.push(Beside::Between(Op::MoveVector, Tested));
                    }
                    for beside in between {
                        add(writer, reader(n), reg, Place::Gap(1), beside);
                    }
                    if matches!(writer, W::ScalarMov | W::ScalarAdd) {
                        for beside in [Beside::Path, Beside::PathOwn] {
                            add(writer, reader(n), reg, Place::Gap(0), beside);
                            add(writer, reader(n), reg, Place::Gap(1), beside);
                        }
                    }
                }
            }
        }
        // The places again, for a register other than S0.
        let tested = Beside::Own(Op::Vector, Tested);
        for reg in [0, 3] {
            for place in [
                Place::LowHigh,
                Place::HighFull,
                Place::FullLow,
                Place::HighLow,
                Place::LoopExit(1),
                Place::LoopExit(2),
                Place::LoopExit(3),
                Place::AcrossLoop,
                Place::DelaySlot,
            ] {
                // The increment of this writer moves on every pass.
                if !stores && matches!(place, Place::LoopExit(2..)) {
                    continue;
                }
                add(writers[0], reader(1), reg, place, tested);
            }
            if stores {
                add(writers[0], reader(2), reg, Place::BackEdge, tested);
            }
        }
    }
    // More ways to write the register in the scalar unit.
    for writer in [W::ScalarFromIndex, W::ScalarMul, W::ScalarMax, W::ScalarOr] {
        for reader in [R::LoadVector as fn(u8) -> R, R::StoreVector] {
            for reg in [0, 3] {
                for n in [0, 1] {
                    for beside in [none, Beside::Path, Beside::PathOwn] {
                        add(writer, reader(n), reg, Place::Gap(0), beside);
                        add(writer, reader(n), reg, Place::Gap(1), beside);
                    }
                }
            }
        }
    }
    // A move before a load through the same register by its own slot.
    for writer in [W::LoadMovI32, W::LoadMovImm, W::LoadLocalFrom] {
        for reg in [0, 3, 17] {
            for n in [0, 1, 4] {
                for beside in [Beside::Prior, Beside::PriorInc] {
                    add(writer, R::LoadVector(n), reg, Place::Gap(0), beside);
                }
                for beside in [
                    Beside::Between(Op::Vector, Tested),
                    Beside::Between(Op::MoveScalar, Other),
                    Beside::Between(Op::MoveVector, Tested),
                    Beside::BetweenPath,
                    Beside::BetweenPathOwn,
                ] {
                    add(writer, R::LoadVector(n), reg, Place::Gap(1), beside);
                }
            }
        }
    }
    out
}

pub struct Program {
    pub text: Vec<u8>,
    pub cases: Vec<Case>,
    pub stale: Vec<StaleAddress>,
}

/// Wait, HALT, wait.
const TAIL: u32 = 9 * 32;

fn build(cases: &[Case]) -> Result<Text> {
    // The entry sequence of the qualified native kernels, nine words.
    let native = Plan {
        kernel: Pointwise::U32XorAdd,
        unroll: 1,
    }
    .emit()?;
    let mut t = Text(native[..288].to_vec());
    for k in 0..FILLS as u32 {
        t.push(index(0, k));
        t.wait();
        t.push(load(17, IRF, FILLED + k, 0));
        t.wait();
        t.push(store(7, LONG, 0, FILLED + k).imm(k << 8));
    }
    for (at, v) in [
        (0, 0x55),
        (OLD, SCALARS[0]),
        (NEW, SCALARS[1]),
        (0x300, NEW),
    ] {
        t.push(set(SRF + 5, v));
        t.wait();
        t.push(store(5, LONG, 0, SRF + 5).imm(at));
    }
    t.push(set(7, 0));
    t.push(set(SRF + 23, 0));
    t.push(index(0, FILLS as u32));
    t.wait();
    t.push(store(0, IRF, 0, ADDRESS));
    t.push(store(0, IRF, 0, ADDRESS + 3));
    t.push(index(4, NEW));
    t.push(load(5, SMALL + 1, 0xe1, 0));
    t.push(load(5, SMALL, 0xe2, 0));
    t.wait();
    for (i, c) in cases.iter().enumerate() {
        c.emit(&mut t, i as u32);
    }
    t.wait();
    t.push(Inst {
        scalar: 32 << 2,
        vector: 32 << 45,
        ..NOP
    });
    t.wait();
    Ok(t)
}

pub fn programs() -> Result<Vec<Program>> {
    let mut out = Vec::new();
    let all = cases();
    let mut rest = &all[..];
    while !rest.is_empty() {
        let mut n = rest.len().min(64);
        let text = loop {
            let t = build(&rest[..n])?.0;
            if t.len() <= KERNEL_BYTES as usize {
                break t;
            }
            n -= 1;
        };
        out.push(Program {
            stale: Kernel::binary(&text)?.stale_addresses()?,
            cases: rest[..n].to_vec(),
            text,
        });
        rest = &rest[n..];
    }
    Ok(out)
}

impl Program {
    /// Byte range of each case in the text.
    pub fn offsets(&self) -> Result<Vec<std::ops::Range<u32>>> {
        (0..self.cases.len())
            .map(|n| {
                let end = |n: usize| build(&self.cases[..n]).map(|t| t.0.len() as u32 - TAIL);
                Ok(end(n)?..end(n + 1)?)
            })
            .collect()
    }

    pub fn authenticate(&self) -> Result<Authenticated<'_>> {
        let spec = KernelSpec {
            text_sha384: sha384(&self.text),
            operands: &[Operand::Input(Element::U32), Operand::Output(Element::U32)],
            scalar_words: 0,
            validate: |tensors, _, space| {
                let [input, output] = tensors else {
                    return Err(PacketError::Length);
                };
                let shape = |t: &Tensor, rows: u32| {
                    Ok(*t == Tensor::dense(t.buffer, &[LANES as u32, rows, TPCS as u32])?)
                };
                if space.base != [0; 5]
                    || space.grid != [1, 1, TPCS as u32, 1, 1]
                    || space.box_size != [1; 5]
                    || space.first_tpc != 0
                    || !shape(input, FILLS as u32 + 1)?
                    || !shape(output, output.size[1])?
                {
                    return Err(PacketError::Job);
                }
                Ok(())
            },
        };
        let kernel = Kernel::binary(&self.text)?;
        Ok(if self.stale.is_empty() {
            spec.authenticate(kernel)?
        } else {
            if spec.authenticate(Kernel::binary(&self.text)?).err()
                != Some(PacketError::StaleAddress(self.stale[0]))
            {
                return Err("the ordinary entry took a probe".into());
            }
            spec.authenticate_stale_address_probe(kernel, &self.stale)?
        })
    }
}

pub fn offline() -> Result<()> {
    let programs = programs()?;
    for p in &programs {
        p.authenticate()?;
    }
    println!(
        "PASS {} cases in {} texts, {} refused pairs",
        programs.iter().map(|p| p.cases.len()).sum::<usize>(),
        programs.len(),
        programs.iter().map(|p| p.stale.len()).sum::<usize>()
    );
    Ok(())
}

pub fn write(folder: &Path) -> Result<()> {
    std::fs::create_dir(folder)?;
    for (i, p) in programs()?.iter().enumerate() {
        std::fs::write(folder.join(format!("{i:02}.bin")), &p.text)?;
        let names: Vec<_> = p.cases.iter().map(|c| c.label() + "\n").collect();
        std::fs::write(folder.join(format!("{i:02}.txt")), names.concat())?;
    }
    Ok(())
}

/// Report every refused pair in raw kernel texts or ELF objects.
pub fn scan(files: &[&str]) -> Result<()> {
    let mut refused = 0;
    for file in files {
        let data = std::fs::read(file)?;
        let kernel = if data.starts_with(b"\x7fELF") {
            Kernel::elf(&data, ".text")?
        } else {
            Kernel::binary(&data)?
        };
        let pairs = kernel
            .stale_addresses()
            .map_err(|e| format!("{file}: {e}"))?;
        refused += usize::from(!pairs.is_empty());
        for p in pairs {
            println!("{file}: {}", PacketError::StaleAddress(p));
        }
    }
    println!("{} texts, {refused} refused", files.len());
    if refused != 0 {
        return Err("refused texts".into());
    }
    Ok(())
}
