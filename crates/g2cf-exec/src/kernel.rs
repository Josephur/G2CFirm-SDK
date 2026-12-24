// SPDX-License-Identifier: MIT OR Apache-2.0
//! Already-linked TPC text or a relocation-free executable section in a
//! little-endian ELF object. The SDK marks its TPC objects EM_386. The
//! caller must establish architecture and kernel provenance independently.
use crate::{
    arena::{Arena, Span},
    packets::PacketError as Error,
    tpc::KERNEL_BYTES,
};

#[derive(Debug)]
pub struct Kernel<'a>(&'a [u8]);
fn field<const N: usize>(data: &[u8], off: usize) -> Result<[u8; N], Error> {
    data.get(off..)
        .and_then(|b| b.first_chunk())
        .copied()
        .ok_or(Error::Length)
}
fn word(data: &[u8], off: usize) -> Result<u32, Error> {
    Ok(u32::from_le_bytes(field(data, off)?))
}
fn half(data: &[u8], off: usize) -> Result<usize, Error> {
    Ok(u16::from_le_bytes(field(data, off)?) as usize)
}
impl<'a> Kernel<'a> {
    pub fn binary(text: &'a [u8]) -> Result<Self, Error> {
        if text.is_empty() || text.len() > KERNEL_BYTES as usize || !text.len().is_multiple_of(4) {
            return Err(Error::Length);
        }
        Ok(Self(text))
    }
    pub fn elf(data: &'a [u8], name: &str) -> Result<Self, Error> {
        if !data.starts_with(b"\x7fELF")
            || data.get(5..7) != Some(&[1, 1])
            || name.is_empty()
            || !matches!(half(data, 16)?, 1 | 2)
            || word(data, 20)? != 1
        {
            return Err(Error::Job);
        }
        let (shoff, header, entry) = match data[4] {
            1 => (word(data, 32)? as usize, 52, 40),
            2 => (
                usize::try_from(u64::from_le_bytes(field(data, 40)?)).map_err(|_| Error::Length)?,
                64,
                64,
            ),
            _ => return Err(Error::Job),
        };
        let count = half(data, header - 4)?;
        let strings = half(data, header - 2)?;
        if shoff < header
            || half(data, header - 12)? != header
            || half(data, header - 6)? != entry
            || count == 0
            || strings >= count
            || strings == 0
        {
            return Err(Error::Length);
        }
        let table = data
            .get(shoff..)
            .and_then(|b| b.get(..entry * count))
            .ok_or(Error::Length)?;
        let section = |i: usize| &table[i * entry..(i + 1) * entry];
        let body = |s: &[u8]| -> Result<&'a [u8], Error> {
            let (start, len) = if entry == 40 {
                (word(s, 16)? as u64, word(s, 20)? as u64)
            } else {
                (
                    u64::from_le_bytes(field(s, 24)?),
                    u64::from_le_bytes(field(s, 32)?),
                )
            };
            let end = start.checked_add(len).ok_or(Error::Length)?;
            if start < header as u64
                || end > data.len() as u64
                || (start < shoff as u64 + table.len() as u64 && end > shoff as u64)
            {
                return Err(Error::Length);
            }
            Ok(&data[start as usize..end as usize])
        };
        if word(section(strings), 4)? != 3 {
            return Err(Error::Job);
        }
        let names = body(section(strings))?;
        let mut found = None;
        for i in 1..count {
            let s = section(i);
            let tail = names.get(word(s, 0)? as usize..).ok_or(Error::Length)?;
            let end = tail.iter().position(|&x| x == 0).ok_or(Error::Job)?;
            if &tail[..end] == name.as_bytes()
                && (found.replace(i).is_some() || word(s, 4)? != 1 || word(s, 8)? & 7 != 6)
            {
                return Err(Error::Job);
            }
        }
        let index = found.ok_or(Error::Job)?;
        for i in 1..count {
            let s = section(i);
            if matches!(word(s, 4)?, 4 | 9)
                && word(s, if entry == 40 { 28 } else { 44 })? as usize == index
            {
                return Err(Error::Job);
            }
        }
        Self::binary(body(section(index))?)
    }
    pub fn text(&self) -> &'a [u8] {
        self.0
    }
    /// Every place where this text loses a scalar register write because an
    /// auto-incrementing local access follows it directly.
    /// [`crate::tpc::KernelSpec::authenticate`] refuses a text with any. The
    /// rule and its limits are in the crate README.
    pub fn stale_addresses(&self) -> Result<Vec<crate::tpc::StaleAddress>, Error> {
        crate::tpc::stale_addresses(self.0)
    }
    pub fn image(&self) -> Vec<u8> {
        let mut out = vec![0; KERNEL_BYTES as usize];
        out[..self.0.len()].copy_from_slice(self.0);
        out
    }
    pub fn reserve(&self, arena: &mut Arena) -> Result<Span, crate::arena::Error> {
        arena.persistent(KERNEL_BYTES, KERNEL_BYTES)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn object() -> Vec<u8> {
        let mut blob = vec![0; 240];
        blob[..7].copy_from_slice(b"\x7fELF\x01\x01\x01");
        for (off, v) in [
            (16, 1u32),
            (20, 1),
            (32, 80),
            (40, 52),
            (46, 40),
            (48, 4),
            (50, 1),
            (124, 3),
            (136, 52),
            (140, 7),
            (160, 1),
            (164, 1),
            (168, 6),
            (176, 64),
            (180, 8),
        ] {
            blob[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        blob[52..59].copy_from_slice(b"\0.text\0");
        blob[64..72].fill(33);
        blob
    }
    #[test]
    fn truncation_and_relocation() {
        let mut b = object();
        for i in 0..b.len() {
            assert!(Kernel::elf(&b[..i], ".text").is_err())
        }
        let k = Kernel::elf(&b, ".text").unwrap();
        assert_eq!(k.text(), [33; 8]);
        assert!(k.image()[8..].iter().all(|&v| v == 0));
        assert!(Kernel::elf(&b, ".bad").is_err());
        b[204] = 9;
        b[228] = 2;
        assert!(Kernel::elf(&b, ".text").is_err());
        b[204] = 0;
        b[180..184].fill(255);
        assert!(Kernel::elf(&b, ".text").is_err());
    }
    #[test]
    fn alignment_and_tail() {
        let mut a = Arena::hbm(0x1001_6000_0000_0080, 131072).unwrap();
        let k = Kernel::binary(&[1; 32]).unwrap();
        assert_eq!(k.reserve(&mut a).unwrap().address() % 65536, 0);
        assert!(k.reserve(&mut a).is_err());
        for len in [0, 1, 65540] {
            assert!(Kernel::binary(&vec![0; len]).is_err())
        }
    }
}
