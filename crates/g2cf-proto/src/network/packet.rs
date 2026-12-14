//! Tier B gaudi2_arc_eng_packets.h and HCL Gaudi 2 serializers.
//! Explicit words avoid dependence on host C bitfield layout.

use super::{COMMUNICATORS, EDMA_PM, EDMA_SLAVE, MAX_PORTS, MAX_WORDS, NIC_OUT, NIC_UP, is_sob};
use crate::ProtoError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Global,
    GlobalV2,
    CollectiveContext,
    CreditNop,
    Long,
    ReceiveInOrder,
    SendReceive,
    Short,
    ScaleOut,
    Sibo,
    Linear,
    SiboMemset,
    LinearMemset,
    EdmaContext,
}

/// One complete engine payload, in host-order words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packet<'a> {
    role: u32,
    queue: u32,
    kind: Kind,
    words: &'a [u32],
}

impl<'a> Packet<'a> {
    pub fn parse(role: u32, queue: u32, words: &'a [u32]) -> Result<Self, ProtoError> {
        if words.is_empty() || words.len() > MAX_WORDS {
            return Err(ProtoError::OutOfRange);
        }
        let kind = match (role, queue) {
            (NIC_UP, 0..=1) => up(queue, words),
            (NIC_OUT, 0..=1) => out(queue, words),
            (EDMA_PM..=EDMA_SLAVE, 0..=4) => edma(words),
            _ => None,
        }
        .ok_or(ProtoError::OutOfRange)?;
        Ok(Self {
            role,
            queue,
            kind,
            words,
        })
    }

    pub fn kind(&self) -> Kind {
        self.kind
    }
    pub fn role(&self) -> u32 {
        self.role
    }
    pub fn queue(&self) -> u32 {
        self.queue
    }
    pub fn words(&self) -> &'a [u32] {
        self.words
    }

    /// Credits may exceed the encoded length for a one-word NIC NOP.
    pub fn credit_bytes(&self) -> u32 {
        if self.kind == Kind::CreditNop {
            (self.words[0] >> 15) & 63
        } else {
            self.words.len() as u32 * 4
        }
    }

    pub fn write_le(&self, out: &mut [u8]) -> Result<usize, ProtoError> {
        let expected = self.words.len() * 4;
        if out.len() < expected {
            return Err(ProtoError::BufferTooSmall {
                expected,
                actual: out.len(),
            });
        }
        for (chunk, word) in out.chunks_exact_mut(4).zip(self.words) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        Ok(expected)
    }
}

pub fn packet_valid(role: u32, queue: u32, words: &[u32]) -> bool {
    Packet::parse(role, queue, words).is_ok()
}

fn direction(queue: u32, context: u32) -> bool {
    (context & 8 == 0) == (queue == 1)
}

fn global(w: &[u32], start: u32, limit: usize) -> bool {
    w.len() > 2
        && w.len() - 2 + start as usize <= limit
        && is_sob(w[1])
        && w[2..].iter().all(|&g| {
            g >> 15 == 0
                && (g & 31) <= MAX_PORTS as u32
                && (g & 32 == 0 || (g & 31 != 0 && (g >> 9) & 7 <= 2))
        })
}

fn up(queue: u32, w: &[u32]) -> Option<Kind> {
    let n = w.len() as u32;
    let h = w[0];
    let comm = h >> 11 & 15;
    match h >> 27 {
        0 => {
            if queue != 1 || h & 0x1fff != 0 || n != 2 + ((h >> 19) & 255) {
                return None;
            }
            let start = h >> 14 & 31;
            if h & (1 << 13) == 0 {
                return global(w, start, MAX_PORTS).then_some(Kind::Global);
            }
            (n == 40
                && start == 0
                && is_sob(w[1])
                && w[4] | w[5] | w[7] == 0
                && w[8..]
                    .iter()
                    .all(|&s| s >> 23 == 0 && (s & 8191) + (s >> 15) <= 8192))
            .then_some(Kind::GlobalV2)
        }
        1 => {
            let count = (h >> 15) & 255;
            (direction(queue, h >> 23)
                && h & 0x780 == 0
                && comm < COMMUNICATORS
                && count != 0
                && n == count + 1
                && (h & 127).count_ones() == count
                && (h & 1 == 0 || w[1] >> 10 == 0))
                .then_some(Kind::CollectiveContext)
        }
        2 => {
            let credits = (h >> 15) & 63;
            (n == 1
                && direction(queue, h >> 23)
                && h & 2047 == 0
                && comm < COMMUNICATORS
                && credits != 0
                && credits & 3 == 0)
                .then_some(Kind::CreditNop)
        }
        3 => (n == 3 + ((h >> 25) & 1) + ((h >> 26) & 1)
            && direction(queue, h >> 21)
            && (h >> 13) & 15 < COMMUNICATORS
            && w[2] >> 9 != 0)
            .then_some(Kind::Long),
        5 => (n == 2
            && queue == 1
            && h & 0x70000 == 0
            && h & 32767 != 0
            && (h >> 22) & 15 < COMMUNICATORS
            && w[1] & 0xe00f8 == 0)
            .then_some(Kind::ReceiveInOrder),
        8..=15 => (n == 3
            && direction(queue, h >> 26)
            && (h >> 18) & 15 < COMMUNICATORS
            && (h >> 22) & 3 != 3
            && (w[2] >> 2) & 0x1f_ffff != 0)
            .then_some(Kind::SendReceive),
        16..=31 => (n == 2 + ((h >> 24) & 1)
            && direction(queue, h >> 27)
            && w[1] & 15 < COMMUNICATORS
            && h & 8191 != 0)
            .then_some(Kind::Short),
        _ => None,
    }
}

fn out(queue: u32, w: &[u32]) -> Option<Kind> {
    let h = w[0];
    if h >> 28 == 1 {
        return (queue == 1
            && h & 0x3f_ffff == 0
            && w.len() as u32 == 2 + ((h >> 25) & 7)
            && global(w, (h >> 22) & 7, 6))
        .then_some(Kind::Global);
    }
    let updates = (h >> 5) & 7;
    let qps = (h >> 14) & 31;
    let width = if h & 256 != 0 { 4 } else { 2 };
    let first = 3 + ((h >> 27) & 1);
    (h >> 28 == 0
        && h & 0xe00 == 0
        && direction(queue, h >> 22)
        && updates == (h & 31).count_ones()
        && qps != 0
        && w.len() as u32 == first + updates + qps * width
        && w[1] >> 6 != 0
        && (h & 1 == 0 || w[first as usize] >> 10 == 0)
        && (width == 2
            || w[(first + updates) as usize..]
                .chunks_exact(4)
                .all(|d| d[3] >> 16 == 0)))
    .then_some(Kind::ScaleOut)
}

fn edma(w: &[u32]) -> Option<Kind> {
    let h = w[0];
    match h & 15 {
        8 => {
            let bitmap = h >> 4 & 0x1_ffff;
            (h & 0x07e0_0000 == 0
                && bitmap != 0
                && w.len() as u32 == 2 + (h >> 27)
                && h >> 27 == bitmap.count_ones()
                && (w[1] == 0 || (w[1] >> 27 == 0 && is_sob(w[1] | 0xf800_0000))))
            .then_some(Kind::EdmaContext)
        }
        6 => (w.len() == 5 && h >> 24 == 0 && w[1] != 0).then_some(Kind::LinearMemset),
        0 => (w.len() == 7
            && w[1] >> 28 == 0
            && (w[1] >> 15) & 3 != 3
            && (w[1] >> 17) & 3 != 3
            && (w[1] >> 19) & 3 != 3
            && w[2] != 0)
            .then_some(Kind::Sibo),
        2 if h >> 31 == 0 && is_sob(0xf800_0000 | (h >> 4)) => {
            (w.len() == 4 && w[1] >> 27 == 0 && w[2] != 0).then_some(Kind::SiboMemset)
        }
        1 if h >> 31 == 0 && is_sob(0xf800_0000 | (h >> 4)) => (w.len() == 7
            && w[1] >> 13 == 0
            && w[6] >> 28 == 0
            && w[1] & 3 != 3
            && (w[1] >> 2) & 3 != 3
            && w[2] != 0)
            .then_some(Kind::Linear),
        _ => None,
    }
}

/// The stock-queue subset admitted by this generation. Still preflight
/// every recipient with [`super::Session::stage`] before publication.
pub fn packet_supported(role: u32, queue: u32, w: &[u32]) -> bool {
    let Ok(packet) = Packet::parse(role, queue, w) else {
        return false;
    };
    if w.contains(&super::POISON) {
        return false;
    }
    let h = w[0];
    let profile = |mask: u32, first: usize| {
        let mut values = w[first..].iter().copied();
        (0..7).filter(|i| mask & (1 << i) != 0).all(|i| {
            let Some(v) = values.next() else {
                return false;
            };
            match i {
                0 => matches!(v, 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 24 | 26),
                1 | 2 => (v >> 27) == 9 + 4 * queue && is_sob(v | 0xf800_0000),
                3 => v >> 8 == 0x100160,
                4 => v == 0,
                5 => (1..=65535).contains(&v),
                _ => true,
            }
        })
    };
    match packet.kind() {
        Kind::Global => role == NIC_UP || ((h >> 22) & 7) as usize + w.len() <= 5,
        Kind::CollectiveContext => profile(h & 127, 1),
        Kind::CreditNop => h & (1 << 22) == 0,
        Kind::Long => {
            h & 0x0410_0000 == 0
                && w[2] & 1 == 0
                && (h >> 17) & 7 < 3
                && (w.len() == 3 || w[3] != 0)
        }
        Kind::SendReceive => {
            h & (1 << 25) == 0
                && (w[2] >> 23) & 7 < 3
                && w[1] & ((1 << ((h >> 22) & 3)) - 1) == 0
                && (h >> 8) & 1023 == 0x160
        }
        Kind::Short => h & 0xc0_0000 == 0 && (h >> 13) & 7 < 3 && (w.len() == 2 || w[2] != 0),
        Kind::ScaleOut => {
            let first = 3 + ((h >> 27) & 1) as usize;
            (h >> 14) & 31 == 1
                && h & 256 == 0
                && (h >> 19) & 7 < 3
                && (first == 3 || w[3] != 0)
                && profile(h & 31, first)
        }
        Kind::EdmaContext => (0..17)
            .filter(|i| h & (1 << (i + 4)) != 0)
            .zip(&w[2..])
            .all(|(i, &v)| {
                v == 0
                    || match i {
                        1 | 3 | 7 => v >> 8 == 0x100160,
                        9.. => is_sob(v),
                        _ => true,
                    }
            }),
        Kind::LinearMemset => (w[1] | w[2]) & 127 == 0 && w[3] >> 8 == 0x100160,
        Kind::Linear => {
            w[1] & 3 == (w[1] >> 2) & 3
                && w[6] & 0x0300_0000 == 0
                && (w[2] | w[3] | w[5]) & 127 == 0
                && w[4] >> 8 == 0x100160
                && (w[6] >> 8) & 65535 == 0x160
        }
        _ => false,
    }
}
