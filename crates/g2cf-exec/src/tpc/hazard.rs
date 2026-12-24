// SPDX-License-Identifier: MIT OR Apache-2.0
//! Instruction pairs that lose a scalar register write on Gaudi 2, as
//! measured on HL-225. The rule, its evidence and its limits are in
//! the crate README.
//!
//! An auto-incrementing `ld_l_v` or `st_l_v` takes its address from the unit
//! that holds the address of its own slot, and not from the register, when
//! the instruction before it
//! 1. writes any scalar register from the load slot or by an increment, and
//! 2. left the number of the address register in that slot.
//!
//! A write of the address register by that instruction is then lost.
use super::scan;
use crate::packets::PacketError as Error;

/// Two neighbouring instructions. `writer` sets scalar register `register`,
/// `reader` accesses local memory through it with auto-increment, and the
/// engine uses and increments the value from before the write.
///
/// Both are byte offsets in the kernel text. A compressed 32-byte word holds
/// two instructions, the second one at offset 16.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct StaleAddress {
    pub writer: u32,
    pub reader: u32,
    pub register: u8,
}

#[derive(Clone, Copy)]
enum Slot {
    Load,
    Store,
}

/// The fields of one instruction that the rule needs.
#[derive(Clone, Copy)]
struct Issue {
    offset: u32,
    /// Scalar destination of the scalar unit.
    scalar: Option<u8>,
    /// Scalar destination of the load slot.
    load: Option<u8>,
    /// Address registers with auto-increment, by [`Slot`].
    increments: [Option<u8>; 2],
    /// The register number that each slot leaves behind.
    held: [Option<u8>; 2],
}

fn field(x: u128, at: u32, bits: u32) -> u8 {
    ((x >> at) & ((1 << bits) - 1)) as u8
}

/// Number of a scalar register operand of the load or store slot.
fn srf(operand: u8) -> Option<u8> {
    (0x40..0x64).contains(&operand).then(|| operand - 0x40)
}

const NOP: u8 = 31;

impl Issue {
    /// An instruction without load and store slot, or with empty ones.
    fn empty(offset: u32) -> Self {
        Self {
            offset,
            scalar: None,
            load: None,
            increments: [None; 2],
            held: [Some(0); 2],
        }
    }

    fn arithmetic(mut self, x: u128) -> Self {
        // The other opcodes jump, halt, synchronize or set index registers.
        let writes = matches!(field(x, 2, 6), 0..=0x1f | 0x26 | 0x28 | 0x34..=0x36);
        let destination = field(x, 22, 7);
        self.scalar = (writes && destination < 36).then_some(destination);
        self
    }

    fn memory(mut self, x: u128) -> Self {
        let (op, a, to) = (field(x, 18, 5), field(x, 2, 8), field(x, 10, 8));
        let immediate = (0x70..0x80).contains(&a);
        if matches!(op, 5 | 11 | 12) {
            self.load = srf(to);
        }
        self.held[0] = match op {
            14..=16 => srf(a),
            // A move into a vector or mask register runs in the vector unit.
            5 if !(0x40..0xf0).contains(&to) => srf(a).or((!immediate).then_some(0)),
            4 | 5 | 11 if immediate => None,
            4 | 5 | 11 | 12 | 17 | NOP => Some(0),
            _ => None,
        };
        if matches!(op, 14..=16) && field(x, 38, 2) != 0 {
            self.increments[0] = srf(a);
        }
        let (op, a) = (field(x, 61, 5), field(x, 45, 8));
        self.held[1] = match op {
            4 | 5 | 7..=9 => srf(a),
            // The number counts, here of an index register.
            0 | 11 => (0x80..0xa0).contains(&a).then(|| a - 0x80),
            NOP => Some(0),
            _ => None,
        };
        if matches!(op, 7..=9) && field(x, 74, 2) != 0 {
            self.increments[1] = srf(a);
        }
        self
    }

    fn hides(&self, next: &Self, slot: Slot) -> Option<StaleAddress> {
        let (own, other) = match slot {
            Slot::Load => (0, 1),
            Slot::Store => (1, 0),
        };
        let register = next.increments[own]?;
        let written = [self.scalar, self.load, self.increments[other]].contains(&Some(register));
        let from_memory = self.load.or(self.increments[0]).or(self.increments[1]);
        // Consecutive increments of one slot follow each other correctly.
        (written
            && from_memory.is_some()
            && self.held[own] == Some(register)
            && self.increments[own].is_none())
        .then_some(StaleAddress {
            writer: self.offset,
            reader: next.offset,
            register,
        })
    }
}

/// Refuse a text with any such pair and name the first one.
pub(super) fn none(text: &[u8]) -> Result<(), Error> {
    stale_addresses(text)?
        .first()
        .map_or(Ok(()), |&p| Err(Error::StaleAddress(p)))
}

/// Every pair in the text, in the order of the readers in it. Follows the
/// text and the back edges of its loops, but no jumps.
pub(crate) fn stale_addresses(text: &[u8]) -> Result<Vec<StaleAddress>, Error> {
    // Refuses the word formats that the fields below do not fit.
    scan::needs_h6(text)?;
    let mut issues = Vec::with_capacity(text.len() / 16);
    let mut loops = Vec::new();
    for (word, pair) in (0u32..).zip(text.chunks_exact(32)) {
        let offset = word * 32;
        let half = |b: &[u8]| u128::from_le_bytes(b.try_into().unwrap());
        let (lo, hi) = (half(&pair[..16]), half(&pair[16..]));
        if lo & 1 == 1 {
            for (offset, x) in [(offset, lo), (offset + 16, hi)] {
                let issue = Issue::empty(offset);
                issues.push(if x & 2 == 0 {
                    issue.arithmetic(x)
                } else {
                    issue.memory(x)
                });
            }
        } else if field(lo, 2, 6) == 0x22 {
            // A signed distance to the last word of the body. The word
            // behind LOOP runs once, before the body.
            let distance = (lo >> 70) as u16 as i16;
            let last = i64::from(offset) + i64::from(distance);
            loops.push((i64::from(offset) + 64, last));
            issues.push(Issue::empty(offset));
        } else {
            issues.push(Issue::empty(offset).arithmetic(lo).memory(hi));
        }
    }
    let mut out = Vec::new();
    let mut check = |a: &Issue, b: &Issue| {
        out.extend(
            [Slot::Load, Slot::Store]
                .into_iter()
                .filter_map(|s| a.hides(b, s)),
        );
    };
    for p in issues.windows(2) {
        check(&p[0], &p[1]);
    }
    for (first, last) in loops {
        let entry = issues.iter().find(|i| i64::from(i.offset) >= first);
        let end = issues.iter().rfind(|i| i64::from(i.offset) & !31 == last);
        if let (Some(entry), Some(end), true) = (entry, end, last >= first) {
            check(end, entry);
        }
    }
    out.sort_by_key(|p| (p.reader, p.writer));
    out.dedup();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        kernel::Kernel,
        tpc::{Element, KernelSpec, Operand},
    };
    use g2cf_proto::crypto::sha384;

    const LOAD: u128 = 31 << 18;
    const STORE: u128 = 31 << 61;
    const SCALAR: u128 = 63 << 2;
    const VECTOR: u128 = 63 << 45;
    const IMM: u8 = 0x7f;

    /// Load-slot and store-slot operations, first source and destination.
    fn load(op: u128, a: u8, to: u8) -> u128 {
        op << 18 | u128::from(a) << 2 | u128::from(to) << 10
    }
    fn store(op: u128, a: u8) -> u128 {
        op << 61 | u128::from(a) << 45
    }
    fn s(n: u8) -> u8 {
        0x40 + n
    }
    fn mov(from: u8, to: u8) -> u128 {
        load(5, from, to)
    }
    fn ld_inc(r: u8) -> u128 {
        load(14, s(r), 4) | 1 << 38
    }
    fn st_inc(r: u8) -> u128 {
        store(7, s(r)) | 1 << 74
    }
    fn scalar_mov(to: u8) -> u128 {
        8 << 2 | 24 << 8 | u128::from(to) << 22 | VECTOR
    }

    type Word = [u128; 2];
    const NOP: Word = [SCALAR | VECTOR, LOAD | STORE];
    fn full(scalar: u128, load: u128, store: u128) -> Word {
        [scalar, load | store]
    }
    fn l(x: u128) -> Word {
        full(NOP[0], x, STORE)
    }
    fn st(x: u128) -> Word {
        full(NOP[0], LOAD, x)
    }
    fn both(a: u128, b: u128) -> Word {
        full(NOP[0], a, b)
    }
    fn half(word: Word) -> u128 {
        word[1] | 3
    }
    const EMPTY: u128 = SCALAR | VECTOR | 1;
    /// `loop 0, count, 1, <` over this many body words.
    fn repeat(count: u128, body: u128) -> Word {
        [
            0x7041_0088 | count << 38 | ((body + 1) * 32) << 70,
            1 | 2 << 32,
        ]
    }
    fn text(words: &[Word]) -> Vec<u8> {
        words
            .iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect()
    }
    fn pairs(words: &[Word]) -> Vec<(u32, u32, u8)> {
        stale_addresses(&text(words))
            .unwrap()
            .iter()
            .map(|p| (p.writer, p.reader, p.register))
            .collect()
    }
    fn stale(a: Word, b: Word) -> bool {
        !pairs(&[a, b]).is_empty()
    }

    #[test]
    fn the_reported_pair() {
        let words = [NOP, l(mov(s(24), s(0))), l(ld_inc(0)), NOP];
        assert_eq!(pairs(&words), [(32, 64, 0)]);
        // One instruction between them is enough.
        assert!(pairs(&[words[1], NOP, words[2]]).is_empty());
        // Without increment the address comes from the register.
        assert!(!stale(words[1], l(load(14, s(0), 4))));
        // Another register is only at risk if its number is in the slot.
        assert!(!stale(l(mov(s(24), s(3))), l(ld_inc(3))));
        assert!(!stale(l(mov(s(24), s(3))), l(ld_inc(0))));
    }

    #[test]
    fn every_form_of_the_access() {
        let write = l(mov(s(24), s(0)));
        for op in 14..=16 {
            for code in 1..=3 {
                assert!(stale(write, l(load(op, s(0), 4) | code << 38)));
            }
        }
        for op in 7..=9 {
            for code in 1..=3 {
                assert!(stale(write, st(store(op, s(0)) | code << 74)));
            }
        }
        // Other operations that have the same bits set.
        for op in [4, 5, 11, 12] {
            assert!(!stale(write, l(load(op, s(0), s(9)) | 1 << 38)));
        }
        for op in [4, 5, 11] {
            assert!(!stale(write, st(store(op, s(0)) | 1 << 74)));
        }
    }

    #[test]
    fn writes_and_what_the_load_slot_leaves_behind() {
        let (ld, st) = (l(ld_inc(0)), st(st_inc(0)));
        // Moves and scalar loads with a register source, then ld_g.
        for write in [mov(s(9), s(0)), load(11, s(9), s(0)), load(12, 0xa0, s(0))] {
            assert!(stale(l(write), ld) && stale(l(write), st));
        }
        // An immediate stays in the load slot, and the store slot is empty.
        for write in [mov(IMM, s(0)), mov(0x70, s(0)), load(11, IMM, s(0))] {
            assert!(!stale(l(write), ld) && stale(l(write), st));
        }
        // Consecutive increments of one slot are right, across slots not.
        assert!(!stale(ld, ld) && !stale(st, st));
        assert!(stale(ld, st) && stale(st, ld));
        // The operation beside a store that writes.
        for (beside, bad) in [
            (load(14, s(0), 9), true),
            (load(14, s(5), 9), false),
            (load(14, IMM, 9), false),
            (mov(s(5), s(29)), true),
            (mov(IMM, s(29)), false),
            (mov(s(5), 9), false),
            (mov(s(0), 9), true),
            (mov(s(0), 0xf3), true),
            (mov(s(5), 0xf3), false),
            (mov(s(5), 0xe3), true),
            (mov(3, 9), true),
            (load(4, s(5), 0x82), true),
            (load(4, IMM, 0x82), false),
            (load(17, 0x83, 9), true),
        ] {
            assert_eq!(stale(both(beside, st_inc(0)), ld), bad, "{beside:#x}");
        }
        // Register 3 needs a vector operation with its number.
        for (beside, bad) in [
            (load(14, s(3), 9), true),
            (mov(s(3), 9), true),
            (mov(s(3), s(29)), false),
            (mov(3, 9), false),
            (load(17, 0x83, 9), false),
            (LOAD, false),
        ] {
            assert_eq!(
                stale(both(beside, st_inc(3)), l(ld_inc(3))),
                bad,
                "{beside:#x}"
            );
        }
    }

    #[test]
    fn what_the_store_slot_leaves_behind() {
        for r in [0, 3, 17] {
            for (beside, bad) in [
                (store(7, s(r)), true),
                (store(5, s(r)), true),
                (store(4, s(r)), true),
                (store(11, 0x80 + r), true),
                (store(0, 0x80 + r), true),
                (store(6, 0xa0 + r), false),
                (store(7, s(5)), false),
                (store(5, IMM), false),
                (STORE, r == 0),
            ] {
                let write = mov(s(24), s(r));
                assert_eq!(
                    stale(both(write, beside), st(st_inc(r))),
                    bad,
                    "S{r} {beside:#x}"
                );
            }
        }
    }

    #[test]
    fn scalar_unit_writes_need_a_memory_write_beside_them() {
        for r in [0, 3] {
            let next = [l(ld_inc(r)), st(st_inc(r))];
            let write = |a, b| full(scalar_mov(r), a, b);
            for reader in next {
                assert!(!stale(write(LOAD, STORE), reader));
            }
            assert_eq!(stale(write(mov(s(5), s(29)), STORE), next[1]), r == 0);
            assert!(stale(write(mov(s(5), s(29)), store(7, s(r))), next[1]));
            assert_eq!(stale(write(LOAD, st_inc(27)), next[0]), r == 0);
            assert!(stale(write(load(14, s(r), 9), st_inc(27)), next[0]));
            assert!(!stale(write(load(14, s(r), 9), STORE), next[0]));
        }
        // JMPR, HALT, SET_INDX and an empty unit have no scalar destination.
        for op in [0x24, 0x20, 0x27, 0x3f] {
            let word = full(op << 2 | VECTOR, mov(s(5), s(29)), STORE);
            assert!(!stale(word, st(st_inc(0))));
        }
    }

    #[test]
    fn compressed_words() {
        let (w, r) = (l(mov(s(24), s(0))), l(ld_inc(0)));
        let at = |words: &[Word]| pairs(words);
        assert_eq!(at(&[[half(w), half(r)]]), [(0, 16, 0)]);
        assert_eq!(at(&[[EMPTY, half(w)], r]), [(16, 32, 0)]);
        assert_eq!(at(&[w, [half(r), EMPTY]]), [(0, 32, 0)]);
        assert_eq!(at(&[[EMPTY, half(w)], [half(r), EMPTY]]), [(16, 32, 0)]);
        assert!(at(&[[half(w), EMPTY], r]).is_empty());
        assert!(at(&[w, [EMPTY, half(r)]]).is_empty());
        // An immediate that looks like the pair is not an instruction.
        let imm = 0xffff_ffff << 96;
        assert!(at(&[[EMPTY | imm, half(NOP) | imm], r]).is_empty());
    }

    #[test]
    fn loops() {
        let (w, r) = (l(mov(s(24), s(0))), l(ld_inc(0)));
        // Last and first instruction of the body, the reader behind LOOP
        // and its delay slot.
        let back = [NOP, repeat(4, 3), NOP, r, NOP, w, NOP];
        assert_eq!(pairs(&back), [(160, 96, 0)]);
        // The delay slot runs once and directly before the body.
        assert_eq!(pairs(&[repeat(4, 2), w, r, NOP]), [(32, 64, 0)]);
        // A loop may make one pass, so its exit counts.
        assert_eq!(pairs(&[repeat(4, 2), NOP, NOP, w, r]), [(96, 128, 0)]);
        // LOOP itself separates two instructions.
        assert!(pairs(&[w, repeat(4, 2), r, NOP, NOP]).is_empty());
        // Compressed ends of the body.
        let ends = [repeat(4, 2), NOP, [half(r), EMPTY], [EMPTY, half(w)], NOP];
        assert_eq!(pairs(&ends), [(112, 64, 0)]);
        // A body of one word that writes and reads.
        let one = [repeat(4, 1), NOP, [half(r), half(w)], NOP];
        assert_eq!(pairs(&one), [(80, 64, 0)]);
        // Targets outside the text or before the body add nothing.
        for body in [0, 40, 1000] {
            assert!(pairs(&[repeat(4, body), NOP, r, w]).is_empty());
        }
    }

    #[test]
    fn admission_names_the_pair_and_only_the_probe_entry_takes_it() {
        let bad = text(&[NOP, l(mov(s(24), s(0))), l(ld_inc(0)), NOP]);
        let good = text(&[NOP, l(mov(s(24), s(0))), NOP, l(ld_inc(0))]);
        let spec = |text: &[u8]| KernelSpec {
            text_sha384: sha384(text),
            operands: &[Operand::Output(Element::U32)],
            scalar_words: 0,
            validate: |_, _, _| Ok(()),
        };
        let kernel = |text| Kernel::binary(text).unwrap();
        let pair = StaleAddress {
            writer: 32,
            reader: 64,
            register: 0,
        };
        let error = spec(&bad).authenticate(kernel(&bad)).err().unwrap();
        assert_eq!(error, Error::StaleAddress(pair));
        let message = error.to_string();
        assert!(message.contains("S0 at byte 0x40") && message.contains("S0 at byte 0x20"));
        assert_eq!(kernel(&bad).stale_addresses().unwrap(), [pair]);
        assert!(spec(&good).authenticate(kernel(&good)).is_ok());

        let probe = |text, expected: &[StaleAddress]| {
            spec(text)
                .authenticate_stale_address_probe(kernel(text), expected)
                .map(|_| ())
        };
        assert_eq!(probe(&bad, &[pair]), Ok(()));
        let other = StaleAddress { reader: 96, ..pair };
        for list in [&[][..], &[other], &[pair, other]] {
            assert_eq!(probe(&bad, list), Err(Error::Job));
        }
        assert_eq!(probe(&good, &[]), Err(Error::Job));
        assert_eq!(probe(&good, &[pair]), Err(Error::Job));
        // The digest still counts.
        let wrong = spec(&good).authenticate_stale_address_probe(kernel(&bad), &[pair]);
        assert_eq!(wrong.err(), Some(Error::Job));
    }
}
