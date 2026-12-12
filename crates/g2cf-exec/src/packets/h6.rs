// SPDX-License-Identifier: MIT OR Apache-2.0
//! One initialization on a drained stock compute stream. See the H6
//! register, scheduler and firmware evidence in CORPUS_TRACEABILITY.md.
use super::{Ccb, PacketError as Error, Result, core_span};
use crate::{
    arena::{Arena, Span},
    tpc::H6_BYTES,
};

const TPCS: usize = 24;
const WORDS: usize = 8;
pub(crate) const READBACK_BYTES: u64 = (TPCS * WORDS * 4) as u64;
const FIRST_REGISTER: u32 = 0xdc4;
const MEM_FENCE: u32 = 12 | (1 << 5) | (1 << 7); // ARC and ARC DMA

fn cfg(i: u32) -> u32 {
    // Low 32 bits of mmDCOREd_TPCt_CFG_BASE. No DCORE0_TPC6.
    0xfc00_b000 + (i / 6) * 0x20_0000 + (i % 6) * 0x1_0000
}

/// Only a complete register comparison can construct this value.
pub(crate) struct VerifiedH6(Span);

impl VerifiedH6 {
    pub(crate) fn matches(&self, allocation: Span) -> bool {
        self.0 == allocation
    }
}

pub(crate) struct H6Plan {
    table: Span,
    // Register order for contiguous LBW_READ, 32 through 256 intervals.
    words: [u32; WORDS],
}

impl H6Plan {
    pub(crate) fn new(table: Span, engines: [u32; TPCS]) -> Result<Self> {
        if table.bytes() != H6_BYTES {
            return Err(Error::Length);
        }
        if !table.address().is_multiple_of(4096) {
            return Err(Error::Alignment);
        }
        Arena::hbm(table.address(), H6_BYTES).map_err(|_| Error::Address)?;
        let mut ids = engines;
        ids.sort_unstable();
        if !ids.into_iter().eq(6..30) {
            return Err(Error::Job);
        }
        let mut words = [0; WORDS];
        for (pair, offset) in words
            .chunks_exact_mut(2)
            .zip([0xb8000, 0x9c000, 0x68000, 0])
        {
            let va = table.address() + offset;
            pair.copy_from_slice(&[va as u32, (va >> 32) as u32]);
        }
        Ok(Self { table, words })
    }

    /// Append a static TPC barrier job after this sequence, drain, then
    /// compare the entire readback before publishing any lookup command.
    pub(crate) fn emit(&self, ccb: &mut Ccb, dst: u32) -> Result<()> {
        if !ccb.words.is_empty()
            || !dst.is_multiple_of(128)
            || dst >> 28 != 5
            || !core_span(dst, READBACK_BYTES as u32)
        {
            return Err(Error::Address);
        }
        for i in 0..TPCS as u32 {
            for pair in (0..WORDS).step_by(2).rev() {
                for index in [pair, pair + 1] {
                    ccb.push(&[
                        1,
                        cfg(i) + FIRST_REGISTER + 4 * index as u32,
                        self.words[index],
                    ]);
                }
            }
        }
        ccb.push(&[MEM_FENCE]);
        for i in 0..TPCS as u32 {
            ccb.push(&[11, cfg(i) + FIRST_REGISTER, dst + i * 32, 32]);
        }
        ccb.push(&[MEM_FENCE]);
        Ok(())
    }

    pub(crate) fn verify(&self, bytes: &[u8]) -> Result<VerifiedH6> {
        if bytes.len() != READBACK_BYTES as usize
            || !bytes.iter().copied().eq(self
                .words
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .cycle()
                .take(bytes.len()))
        {
            return Err(Error::Sync);
        }
        Ok(VerifiedH6(self.table))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x1001_6000_fffc_0000;
    fn span(start: u64, n: u64) -> Span {
        Arena::hbm(start, n).unwrap().backing()
    }
    fn ids() -> [u32; 24] {
        std::array::from_fn(|i| 29 - i as u32)
    }

    #[test]
    fn reject_bad_mapping_and_incomplete_or_duplicate_cluster() {
        for bad in [
            span(BASE + 128, H6_BYTES),
            span(BASE, H6_BYTES - 1),
            Arena::sram(crate::arena::SRAM_BYTES)
                .unwrap()
                .backing()
                .subspan(0, H6_BYTES)
                .unwrap(),
        ] {
            assert!(H6Plan::new(bad, ids()).is_err());
        }
        for wrong in [5, 6, 30] {
            let mut cores = ids();
            cores[0] = wrong;
            assert!(H6Plan::new(span(BASE, H6_BYTES), cores).is_err());
        }
        let plan = H6Plan::new(span(BASE, H6_BYTES), ids()).unwrap();
        for dst in [0, 0x50000004, 0x5fffff80, 0x90000000] {
            assert!(plan.emit(&mut Ccb::new(0, 256, 4).unwrap(), dst).is_err());
        }
    }

    #[test]
    fn audit_all_packets_and_fetch_boundaries() {
        // Independent 1.24.2 CFG table and values spanning a low-word carry.
        let bases = [
            0xfc00, 0xfc01, 0xfc02, 0xfc03, 0xfc04, 0xfc05, 0xfc20, 0xfc21, 0xfc22, 0xfc23, 0xfc24,
            0xfc25, 0xfc40, 0xfc41, 0xfc42, 0xfc43, 0xfc44, 0xfc45, 0xfc60, 0xfc61, 0xfc62, 0xfc63,
            0xfc64, 0xfc65,
        ];
        let pairs = [
            (0xbddc, BASE),
            (0xbdd4, 0x1001_6001_0002_8000),
            (0xbdcc, 0x1001_6001_0005_c000),
            (0xbdc4, 0x1001_6001_0007_8000),
        ];
        let plan = H6Plan::new(span(BASE, H6_BYTES), ids()).unwrap();
        let mut expected = Vec::new();
        let mut readback = Vec::new();
        for base in bases {
            for (reg, va) in pairs {
                expected.push(vec![1, (base << 16) + reg, va as u32]);
                expected.push(vec![1, (base << 16) + reg + 4, (va >> 32) as u32]);
            }
            for (_, va) in pairs.iter().rev() {
                readback.extend(va.to_le_bytes());
            }
        }
        expected.push(vec![0xac]);
        for (i, base) in bases.into_iter().enumerate() {
            expected.push(vec![
                11,
                (base << 16) + 0xbdc4,
                0x50001000 + i as u32 * 32,
                32,
            ]);
        }
        expected.push(vec![0xac]);
        for start in 0..64 {
            let mut ccb = Ccb::new(start * 4, 256, 4).unwrap();
            plan.emit(&mut ccb, 0x50001000).unwrap();
            let words = ccb.finish().unwrap();
            let mut p = 0;
            for command in &expected {
                if words[p] & 31 == 5 {
                    p += 1 + (words[p] >> 5) as usize;
                    assert_eq!((p + start as usize) % 64, 0);
                }
                assert!((p + start as usize) % 64 + command.len() <= 64);
                assert_eq!(&words[p..p + command.len()], command);
                p += command.len();
            }
            assert_eq!(p, words.len());
        }
        plan.verify(&readback).unwrap();
        assert!(plan.verify(&readback[..32]).is_err());
        for i in (0..readback.len()).step_by(4) {
            readback[i] ^= 1;
            assert!(plan.verify(&readback).is_err());
            readback[i] ^= 1;
        }
    }
}
