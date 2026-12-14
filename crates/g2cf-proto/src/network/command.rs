//! Checked producers for the HCL Gaudi 2 engine encodings used by G2N1.
//! Return words without a scheduler prefix. Zero-sized cells, truncating
//! field values and addresses that need a different high context fail.

use super::{COMMUNICATORS, MAX_PORTS, MAX_WORDS, NIC_OUT, NIC_UP, Packet, is_sob};
use crate::ProtoError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Port {
    pub engines: u8,
    pub peer: u8,
    pub sub_nic: u8,
    pub ports_per_rank: u8,
}

impl Port {
    fn encode(self) -> Result<u32, ProtoError> {
        if self.engines == 0
            || self.engines as usize > MAX_PORTS
            || self.peer >= 8
            || self.sub_nic >= self.ports_per_rank
            || self.ports_per_rank > 3
        {
            return Err(ProtoError::OutOfRange);
        }
        Ok(u32::from(self.engines)
            | 32
            | u32::from(self.peer) << 6
            | u32::from(self.sub_nic) << 9
            | u32::from(self.ports_per_rank) << 12)
    }
}

/// One 64-element cache-line geometry shared by the NIC short, long,
/// point-to-point and scale-out forms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cell {
    pub address: u64,
    pub elements: u32,
    pub ports: u8,
    pub context: u8,
    pub notify: bool,
    pub wait: bool,
}

#[derive(Clone, Copy)]
struct Counts {
    lines: u32,
    tail: u32,
    pad: u32,
    flags: u32,
}

impl Cell {
    fn counts(&self, bits: u32) -> Result<Counts, ProtoError> {
        if self.context >= 16
            || self.elements == 0
            || !(1..=3).contains(&self.ports)
            || self.address >> 40 != 0x100160
        {
            return Err(ProtoError::OutOfRange);
        }
        let ports = u32::from(self.ports);
        let total = self.elements.div_ceil(64);
        let lines = total.div_ceil(ports);
        if lines >= 1 << bits || total >= 1 << 26 {
            return Err(ProtoError::OutOfRange);
        }
        Ok(Counts {
            lines,
            tail: lines * ports - total,
            pad: total * 64 - self.elements,
            flags: u32::from(self.notify) | u32::from(self.wait) << 1,
        })
    }

    pub fn point(
        self,
        comm: u32,
        element_bytes: u8,
        advance: bool,
    ) -> Result<[u32; 3], ProtoError> {
        let c = self.counts(21)?;
        if comm >= COMMUNICATORS
            || !matches!(element_bytes, 1 | 2 | 4)
            || !self.address.is_multiple_of(u64::from(element_bytes))
            || self
                .elements
                .checked_mul(u32::from(element_bytes))
                .is_none()
        {
            return Err(ProtoError::OutOfRange);
        }
        Ok([
            1 << 30
                | u32::from(self.context) << 26
                | u32::from(advance) << 24
                | element_bytes.trailing_zeros() << 22
                | comm << 18
                | ((self.address >> 32) as u32 & 0x3ffff),
            self.address as u32,
            c.flags | c.lines << 2 | c.tail << 23 | c.pad << 26,
        ])
    }

    /// A short command omits the high address word, so the caller must
    /// check against the actual high word in the leased collective context.
    pub fn short(self, comm: u32, context_hi: u32) -> Result<[u32; 2], ProtoError> {
        let c = self.counts(13)?;
        if comm >= COMMUNICATORS
            || self.address & 15 != 0
            || (self.address >> 32) as u32 != context_hi
        {
            return Err(ProtoError::OutOfRange);
        }
        Ok([
            1 << 31
                | u32::from(self.context) << 27
                | c.flags << 25
                | c.pad << 16
                | c.tail << 13
                | c.lines,
            self.address as u32 | comm,
        ])
    }

    pub fn long(self, comm: u32) -> Result<[u32; 3], ProtoError> {
        let c = self.counts(23)?;
        if comm >= COMMUNICATORS {
            return Err(ProtoError::OutOfRange);
        }
        Ok([
            3 << 27
                | u32::from(self.context) << 21
                | c.tail << 17
                | comm << 13
                | ((self.address >> 32) as u32 & 8191),
            self.address as u32,
            c.lines << 9 | c.flags << 7 | c.pad << 1,
        ])
    }

    /// One scale-out descriptor, a context refresh and three QPN slots.
    /// Disabled positions must be zero. The reduction type selects the
    /// element width with the reduction indication clear.
    pub fn scale_out(
        self,
        peer: u16,
        qpns: [u16; 3],
        datatype: u8,
        sob: u32,
    ) -> Result<[u32; 8], ProtoError> {
        let c = self.counts(26)?;
        if !matches!(datatype, 0..=8 | 12 | 13)
            || qpns[..self.ports as usize].contains(&0)
            || qpns[self.ports as usize..].iter().any(|&v| v != 0)
        {
            return Err(ProtoError::OutOfRange);
        }
        Ok([
            u32::from(self.context) << 22 | c.tail << 19 | 1 << 14 | c.flags << 12 | 3 << 5 | 0xb,
            c.lines << 6 | c.pad,
            self.address as u32,
            u32::from(datatype) << 1,
            context_sob(self.context, sob)?,
            (self.address >> 32) as u32,
            u32::from(peer) | u32::from(qpns[0]) << 16,
            u32::from(qpns[1]) | u32::from(qpns[2]) << 16,
        ])
    }
}

pub fn context_sob(context: u8, sob: u32) -> Result<u32, ProtoError> {
    if context >= 16 || !is_sob(sob) {
        return Err(ProtoError::OutOfRange);
    }
    Ok((sob & 0x07ff_ffff) | 0x4800_0000 | (u32::from(context < 8) << 29))
}

pub fn credit_nop(context: u8, bytes: u8, advance: bool) -> Result<[u32; 1], ProtoError> {
    if context >= 16 || bytes == 0 || bytes >= 64 || bytes & 3 != 0 {
        return Err(ProtoError::OutOfRange);
    }
    Ok([2 << 27 | u32::from(context) << 23 | u32::from(advance) << 21 | u32::from(bytes) << 15])
}

/// Owned storage for variable-length messages. Only the initialized
/// prefix is returned. No unchecked length is used for subslicing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Command {
    words: [u32; MAX_WORDS],
    len: usize,
}

impl Command {
    fn new() -> Self {
        Self {
            words: [0; MAX_WORDS],
            len: 0,
        }
    }

    pub fn words(&self) -> &[u32] {
        &self.words[..self.len]
    }

    pub fn read_le(role: u32, queue: u32, bytes: &[u8]) -> Result<Self, ProtoError> {
        if !bytes.len().is_multiple_of(4) || bytes.len() > MAX_WORDS * 4 {
            return Err(ProtoError::OutOfRange);
        }
        let mut c = Self::new();
        c.len = bytes.len() / 4;
        for (dst, word) in c.words.iter_mut().zip(bytes.chunks_exact(4)) {
            *dst = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
        }
        Packet::parse(role, queue, c.words())?;
        Ok(c)
    }

    pub fn global(role: u32, first: u8, sob: u32, ports: &[Port]) -> Result<Self, ProtoError> {
        let mut c = Self::new();
        let start = u32::from(first);
        if ports.is_empty() || ports.len() > MAX_PORTS {
            return Err(ProtoError::OutOfRange);
        }
        let n = ports.len() as u32;
        c.words[0] = match role {
            NIC_UP if start + n <= MAX_PORTS as u32 => (start << 14) | (n << 19),
            NIC_OUT if start + n <= 3 => 1 << 28 | start << 22 | n << 25,
            _ => return Err(ProtoError::OutOfRange),
        };
        c.words[1] = sob;
        c.len = 2 + ports.len();
        for (dst, port) in c.words[2..].iter_mut().zip(ports) {
            *dst = port.encode()?;
        }
        Packet::parse(role, 1, c.words())?;
        Ok(c)
    }

    /// Scale-out global table including disabled holes. HCL assigns
    /// active slots ascending sub-NICs and inactive slots descending
    /// ones. All entries are present, including the inactive ones.
    pub fn scale_out_global(sob: u32, active: &[bool]) -> Result<Self, ProtoError> {
        if active.is_empty() || active.len() > 3 || !active.contains(&true) || !is_sob(sob) {
            return Err(ProtoError::OutOfRange);
        }
        let mut c = Self::new();
        c.len = 2 + active.len();
        c.words[0] = 1 << 28 | (active.len() as u32) << 25;
        c.words[1] = sob;
        let count = active.iter().filter(|&&x| x).count() as u32;
        let (mut low, mut high) = (0, active.len() as u32);
        for (i, &enabled) in active.iter().enumerate() {
            let sub = if enabled {
                low += 1;
                low - 1
            } else {
                high -= 1;
                high
            };
            c.words[2 + i] = count | 32 | sub << 9 | count << 12;
        }
        Packet::parse(NIC_OUT, 1, c.words())?;
        Ok(c)
    }

    fn sparse(&mut self, updates: &[Option<u32>], first: usize) -> Result<u32, ProtoError> {
        self.len = first;
        let mut mask = 0;
        for (i, value) in updates.iter().enumerate() {
            if let Some(value) = value {
                self.words[self.len] = *value;
                self.len += 1;
                mask |= 1 << i;
            }
        }
        if mask == 0 {
            return Err(ProtoError::OutOfRange);
        }
        Ok(mask)
    }

    /// DW0..4, QPN, then the packed remote rank/enable map, in that order.
    pub fn context(context: u8, comm: u32, updates: [Option<u32>; 7]) -> Result<Self, ProtoError> {
        if context >= 16 || comm >= COMMUNICATORS {
            return Err(ProtoError::OutOfRange);
        }
        let mut c = Self::new();
        let mask = c.sparse(&updates, 1)?;
        c.words[0] =
            1 << 27 | u32::from(context) << 23 | mask.count_ones() << 15 | comm << 11 | mask;
        Packet::parse(NIC_UP, u32::from(context < 8), c.words())?;
        Ok(c)
    }

    pub fn edma_context(updates: [Option<u32>; 17], sob: Option<u32>) -> Result<Self, ProtoError> {
        let mut c = Self::new();
        let mask = c.sparse(&updates, 2)?;
        c.words[0] = (mask.count_ones() << 27) | mask << 4 | 8;
        if let Some(sob) = sob {
            if !is_sob(sob) {
                return Err(ProtoError::OutOfRange);
            }
            c.words[1] = sob & 0x07ff_ffff;
        }
        Ok(c)
    }
}

/// Unsigned equal-width V3 copy. The command carries only the low 56
/// source address bits, so a different top byte cannot be represented.
pub fn copy(src: u64, dst: u64, bytes: u32, sob: u32, context: u8) -> Result<[u32; 7], ProtoError> {
    if !is_sob(sob)
        || context >= 128
        || src >> 56 != dst >> 56
        || bytes == 0
        || (src | dst | u64::from(bytes)) & 127 != 0
        || src.checked_add(u64::from(bytes) - 1).is_none()
        || dst.checked_add(u64::from(bytes) - 1).is_none()
        || src.abs_diff(dst) < u64::from(bytes)
    {
        return Err(ProtoError::OutOfRange);
    }
    Ok([
        1 | (sob & 0x07ff_ffff) << 4,
        10 | u32::from(context) << 6,
        bytes,
        dst as u32,
        (dst >> 32) as u32,
        src as u32,
        (src >> 32) as u32 & 0xff_ffff,
    ])
}

pub fn fill(
    dst: u64,
    bytes: u32,
    pattern: u32,
    base: u8,
    index: u16,
    context: u8,
) -> Result<[u32; 5], ProtoError> {
    if base >= 8
        || index >= 1024
        || context >= 128
        || bytes == 0
        || (dst | u64::from(bytes)) & 127 != 0
        || dst.checked_add(u64::from(bytes) - 1).is_none()
    {
        return Err(ProtoError::OutOfRange);
    }
    Ok([
        6 | u32::from(base) << 4 | u32::from(index) << 7 | u32::from(context) << 17,
        bytes,
        dst as u32,
        (dst >> 32) as u32,
        pattern,
    ])
}
