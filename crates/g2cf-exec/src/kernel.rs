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
    /// Extract a relocation-free executable section from a little-endian ELF32
    /// or ELF64 object.
    ///
    /// When a `.tpc_metadata` (or `.TPC_METADATA`) section is present, it is
    /// validated via [`crate::tpc::check_tpc_metadata`] and fails closed with
    /// [`Error::PartialStore`] if `partialStore != 0` (such as kernels using
    /// `ST_TNSR_SQZ`), because Direct-SCAL TPC launches program fixed
    /// `TENSOR_CONFIG` fields and Gaudi 2 lacks `ST_TNSR_SQZ_FLUSH`. Objects
    /// without `.tpc_metadata` preserve their existing behavior.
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
        let mut metadata = None;
        for i in 1..count {
            let s = section(i);
            let tail = names.get(word(s, 0)? as usize..).ok_or(Error::Length)?;
            let end = tail.iter().position(|&x| x == 0).ok_or(Error::Job)?;
            let sec_name = &tail[..end];
            if sec_name == name.as_bytes()
                && (found.replace(i).is_some() || word(s, 4)? != 1 || word(s, 8)? & 7 != 6)
            {
                return Err(Error::Job);
            }
            if matches!(sec_name, b".tpc_metadata" | b".TPC_METADATA")
                && (metadata.replace(i).is_some() || word(s, 4)? == 8)
            {
                return Err(Error::Job);
            }
        }
        let index = found.ok_or(Error::Job)?;
        if let Some(meta_idx) = metadata {
            crate::tpc::check_tpc_metadata(body(section(meta_idx))?)?;
        }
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

    fn elf32_with_metadata(meta_name: Option<&[u8]>, meta_bytes: &[u8]) -> Vec<u8> {
        // Sections: 0=null, 1=.shstrtab, 2=.text, [3=meta_name]
        let mut shstrtab = b"\0.shstrtab\0.text\0".to_vec();
        let meta_name_off = meta_name.map(|n| {
            let off = shstrtab.len() as u32;
            shstrtab.extend_from_slice(n);
            shstrtab.push(0);
            off
        });
        let text = [33u8; 32];
        let shstr_off = 52usize;
        let text_off = shstr_off + shstrtab.len();
        let meta_off = text_off + text.len();
        let shoff = meta_off + if meta_name.is_some() { meta_bytes.len() } else { 0 };
        let count: u16 = if meta_name.is_some() { 4 } else { 3 };
        let mut blob = vec![0u8; shoff + usize::from(count) * 40];
        blob[..7].copy_from_slice(b"\x7fELF\x01\x01\x01");
        blob[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
        blob[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
        blob[32..36].copy_from_slice(&(shoff as u32).to_le_bytes());
        blob[40..42].copy_from_slice(&52u16.to_le_bytes());
        blob[46..48].copy_from_slice(&40u16.to_le_bytes());
        blob[48..50].copy_from_slice(&count.to_le_bytes());
        blob[50..52].copy_from_slice(&1u16.to_le_bytes()); // shstrndx
        blob[shstr_off..shstr_off + shstrtab.len()].copy_from_slice(&shstrtab);
        blob[text_off..text_off + text.len()].copy_from_slice(&text);
        if meta_name.is_some() {
            blob[meta_off..meta_off + meta_bytes.len()].copy_from_slice(meta_bytes);
        }
        let write_shdr = |buf: &mut [u8], idx: usize, name: u32, ty: u32, flags: u32, off: usize, size: usize| {
            let s = &mut buf[shoff + idx * 40..shoff + (idx + 1) * 40];
            s[0..4].copy_from_slice(&name.to_le_bytes());
            s[4..8].copy_from_slice(&ty.to_le_bytes());
            s[8..12].copy_from_slice(&flags.to_le_bytes());
            s[16..20].copy_from_slice(&(off as u32).to_le_bytes());
            s[20..24].copy_from_slice(&(size as u32).to_le_bytes());
        };
        write_shdr(&mut blob, 1, 1, 3, 0, shstr_off, shstrtab.len()); // .shstrtab
        write_shdr(&mut blob, 2, 11, 1, 6, text_off, text.len()); // .text (ALLOC|EXEC)
        if let Some(name_off) = meta_name_off {
            write_shdr(&mut blob, 3, name_off, 1, 0, meta_off, meta_bytes.len());
        }
        blob
    }

    fn elf64_with_metadata(meta_bytes: &[u8]) -> Vec<u8> {
        let shstrtab = b"\0.shstrtab\0.text\0.tpc_metadata\0";
        let text = [44u8; 32];
        let shstr_off = 64usize;
        let text_off = shstr_off + shstrtab.len();
        let meta_off = text_off + text.len();
        let shoff = meta_off + meta_bytes.len();
        let count: u16 = 4;
        let mut blob = vec![0u8; shoff + usize::from(count) * 64];
        blob[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        blob[16..18].copy_from_slice(&1u16.to_le_bytes());
        blob[20..24].copy_from_slice(&1u32.to_le_bytes());
        blob[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
        blob[52..54].copy_from_slice(&64u16.to_le_bytes());
        blob[58..60].copy_from_slice(&64u16.to_le_bytes());
        blob[60..62].copy_from_slice(&count.to_le_bytes());
        blob[62..64].copy_from_slice(&1u16.to_le_bytes());
        blob[shstr_off..shstr_off + shstrtab.len()].copy_from_slice(shstrtab);
        blob[text_off..text_off + text.len()].copy_from_slice(&text);
        blob[meta_off..meta_off + meta_bytes.len()].copy_from_slice(meta_bytes);
        let write_shdr = |buf: &mut [u8], idx: usize, name: u32, ty: u32, flags: u64, off: usize, size: usize| {
            let s = &mut buf[shoff + idx * 64..shoff + (idx + 1) * 64];
            s[0..4].copy_from_slice(&name.to_le_bytes());
            s[4..8].copy_from_slice(&ty.to_le_bytes());
            s[8..16].copy_from_slice(&flags.to_le_bytes());
            s[24..32].copy_from_slice(&(off as u64).to_le_bytes());
            s[32..40].copy_from_slice(&(size as u64).to_le_bytes());
        };
        write_shdr(&mut blob, 1, 1, 3, 0, shstr_off, shstrtab.len());
        write_shdr(&mut blob, 2, 11, 1, 6, text_off, text.len());
        write_shdr(&mut blob, 3, 17, 1, 0, meta_off, meta_bytes.len());
        blob
    }

    #[test]
    fn tpc_metadata_partial_store_checks_synthetic_elfs() {
        // Without `.tpc_metadata`: unchanged behavior.
        let without = elf32_with_metadata(None, &[]);
        assert_eq!(Kernel::elf(&without, ".text").unwrap().text(), [33; 32]);

        // With `.tpc_metadata` and `partialStore == 0`: accepted (ELF32 and ELF64).
        let mut meta = [0u8; 262];
        meta[..4].copy_from_slice(&20u32.to_le_bytes());
        let ok32 = elf32_with_metadata(Some(b".tpc_metadata"), &meta);
        assert_eq!(Kernel::elf(&ok32, ".text").unwrap().text(), [33; 32]);
        let ok64 = elf64_with_metadata(&meta);
        assert_eq!(Kernel::elf(&ok64, ".text").unwrap().text(), [44; 32]);

        // With `.tpc_metadata` and `partialStore != 0`: refused fail-closed.
        meta[42..44].copy_from_slice(&0x0008u16.to_le_bytes()); // tensor 3
        let bad32 = elf32_with_metadata(Some(b".tpc_metadata"), &meta);
        let err = Kernel::elf(&bad32, ".text").unwrap_err();
        assert_eq!(err, Error::PartialStore(0x0008));
        assert!(err.to_string().contains("ST_TNSR_SQZ"));
        let bad64 = elf64_with_metadata(&meta);
        assert_eq!(Kernel::elf(&bad64, ".text").unwrap_err(), Error::PartialStore(0x0008));

        // Uppercase `.TPC_METADATA` with `partialStore != 0`: also refused.
        let bad_upper = elf32_with_metadata(Some(b".TPC_METADATA"), &meta);
        assert_eq!(
            Kernel::elf(&bad_upper, ".text").unwrap_err(),
            Error::PartialStore(0x0008)
        );

        // Truncated `.tpc_metadata` (< 44 bytes): fails closed with Length.
        let truncated = elf32_with_metadata(Some(b".tpc_metadata"), &meta[..43]);
        assert_eq!(Kernel::elf(&truncated, ".text").unwrap_err(), Error::Length);
    }
}
