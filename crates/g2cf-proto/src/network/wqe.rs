//! Driver-format Gaudi 2 work queue entries.
//!
//! Tier B `include/linux/net/intel/gaudi2.h` and the public Gaudi 2
//! `coral-sim/header/gaudi2/fs_core/gaudi2_prm.h` wire structures.
//! This codec covers non-inline LINEAR records without reduction.
//! HCL's rendezvous QPs have a different submission contract. In particular
//! the size in a rendezvous control WQE cannot be the user transfer size.
//! These methods do not select QP attributes or ring a doorbell.

use super::{is_sob, wtd::reduction_ok};
use crate::ProtoError;

const LINEAR: u32 = 2;
const LOW27: u32 = 0x07ff_ffff;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Completion {
    None,
    Queue,
    Sob { lbw: u32, data: u8, increment: bool },
}

impl Completion {
    fn encode(self, rx: bool) -> Result<(u32, u32), ProtoError> {
        Ok(match self {
            Self::None => (0, 0),
            Self::Queue => (2 << 30, 0),
            Self::Sob {
                lbw,
                data,
                increment,
            } => {
                if !is_sob(lbw) || data > if rx { 7 } else { 3 } {
                    return Err(ProtoError::OutOfRange);
                }
                let cmd = u32::from(increment);
                let word = (lbw & LOW27) | ((data as u32) << 27) | (1 << 30);
                if rx {
                    (word, cmd << 31)
                } else {
                    (word | (cmd << 29), 0)
                }
            }
        })
    }

    fn decode(word: u32, rx_cmd: Option<bool>) -> Result<Self, ProtoError> {
        let rx = rx_cmd.is_some();
        let candidate = match word >> 30 {
            0 => Self::None,
            1 => Self::Sob {
                lbw: 0xf800_0000 | (word & LOW27),
                data: ((word >> 27) & if rx { 7 } else { 3 }) as u8,
                increment: rx_cmd.unwrap_or(word & (1 << 29) != 0),
            },
            2 => Self::Queue,
            _ => return Err(ProtoError::OutOfRange),
        };
        if candidate.encode(rx)? != (word, u32::from(rx_cmd.unwrap_or(false)) << 31) {
            return Err(ProtoError::OutOfRange);
        }
        Ok(candidate)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tx {
    pub index: u8,
    pub bytes: u32,
    pub local: u64,
    pub remote: u64,
    pub tag: u32,
    pub completion: Completion,
    pub solicited: bool,
    pub request_ack: bool,
}

impl Tx {
    pub fn encode(self) -> Result<[u32; 8], ProtoError> {
        self.encode_with_reduction(0)
    }

    /// Encode a 32-byte linear TX WQE with an optional Gaudi 2 NIC in-flight
    /// hardware reduction opcode in word 0 bits `[28:16]` (`0` = plain write).
    ///
    /// Tier B `gaudi2_prm.h:325-336`, `include/linux/net/intel/gaudi2.h:287`,
    /// `tests/gaudi2/hlthunk_tests_gaudi2.c:661-664` (`wq_loc=host`, `reduction_en=yes`).
    pub fn encode_with_reduction(self, reduction: u32) -> Result<[u32; 8], ProtoError> {
        let last = self.bytes.checked_sub(1).ok_or(ProtoError::OutOfRange)? as u64;
        if self.local.checked_add(last).is_none() || self.remote.checked_add(last).is_none() {
            return Err(ProtoError::OutOfRange);
        }
        if !reduction_ok(reduction, self.local as u32, self.remote as u32, self.bytes) {
            return Err(ProtoError::OutOfRange);
        }
        let (completion, _) = self.completion.encode(false)?;
        Ok([
            LINEAR
                | ((self.index as u32) << 8)
                | (reduction << 16)
                | (u32::from(self.solicited) << 29)
                | (u32::from(self.request_ack) << 31),
            self.bytes,
            self.local as u32,
            (self.local >> 32) as u32,
            self.remote as u32,
            (self.remote >> 32) as u32,
            self.tag,
            completion,
        ])
    }

    pub fn decode(w: [u32; 8]) -> Result<Self, ProtoError> {
        let (tx, red) = Self::decode_with_reduction(w)?;
        if red != 0 {
            return Err(ProtoError::OutOfRange);
        }
        Ok(tx)
    }

    pub fn decode_with_reduction(w: [u32; 8]) -> Result<(Self, u32), ProtoError> {
        let reduction = (w[0] >> 16) & 0x1fff;
        let candidate = Self {
            index: (w[0] >> 8) as u8,
            bytes: w[1],
            local: u64::from(w[2]) | (u64::from(w[3]) << 32),
            remote: u64::from(w[4]) | (u64::from(w[5]) << 32),
            tag: w[6],
            completion: Completion::decode(w[7], None)?,
            solicited: w[0] & (1 << 29) != 0,
            request_ack: w[0] & (1 << 31) != 0,
        };
        if candidate.encode_with_reduction(reduction)? != w {
            return Err(ProtoError::OutOfRange);
        }
        Ok((candidate, reduction))
    }
}

/// RX layout has no address field. Addresses must come from a separately
/// authorized mapping. This record is not a substitute for HCL RECV_RDV.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rx {
    pub index: u8,
    pub bytes: u32,
    pub tag: u32,
    pub completion: Completion,
}

impl Rx {
    pub fn encode(self) -> Result<[u32; 4], ProtoError> {
        if self.bytes == 0 {
            return Err(ProtoError::OutOfRange);
        }
        let (completion, cmd) = self.completion.encode(true)?;
        Ok([
            LINEAR | ((self.index as u32) << 8) | cmd,
            completion,
            self.bytes,
            self.tag,
        ])
    }

    pub fn decode(w: [u32; 4]) -> Result<Self, ProtoError> {
        let candidate = Self {
            index: (w[0] >> 8) as u8,
            completion: Completion::decode(w[1], Some(w[0] >> 31 != 0))?,
            bytes: w[2],
            tag: w[3],
        };
        if candidate.encode()? != w {
            return Err(ProtoError::OutOfRange);
        }
        Ok(candidate)
    }
}

/// A valid CQ entry. Only responder entries include a byte count. Neither
/// form proves delivery without the owned CQ and matching WQE generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cqe {
    pub requester: bool,
    pub qpn: u32,
    pub index: u32,
    pub tag: u32,
    /// Reserved and zero for a requester, message size for a responder.
    pub bytes: u32,
}

impl Cqe {
    pub fn encode(self) -> Result<[u32; 4], ProtoError> {
        if self.qpn >= 1 << 24 || self.requester && self.bytes != 0 {
            return Err(ProtoError::OutOfRange);
        }
        Ok([
            1 << 31 | u32::from(self.requester) << 24 | self.qpn,
            self.index,
            self.tag,
            self.bytes,
        ])
    }

    pub fn decode(w: [u32; 4]) -> Result<Self, ProtoError> {
        if w[0] & 0xfe00_0000 != 0x8000_0000 || w[0] & (1 << 24) != 0 && w[3] != 0 {
            return Err(ProtoError::OutOfRange);
        }
        Ok(Self {
            requester: w[0] & (1 << 24) != 0,
            qpn: w[0] & 0xff_ffff,
            index: w[1],
            tag: w[2],
            bytes: w[3],
        })
    }
}

/// PRM doorbell packet for an explicitly named Gaudi 2 physical port.
/// No UMR mapping, producer transition or FIFO credit is implied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Doorbell {
    pub pi: u32,
    pub qpn: u32,
    pub port: u8,
}

impl Doorbell {
    pub fn encode(self) -> Result<[u32; 2], ProtoError> {
        if self.pi >= 1 << 22 || self.qpn >= 1 << 24 || self.port as usize >= super::MAX_PORTS {
            return Err(ProtoError::OutOfRange);
        }
        Ok([self.pi, self.qpn | (u32::from(self.port) << 24)])
    }
    pub fn decode(w: [u32; 2]) -> Result<Self, ProtoError> {
        let d = Self {
            pi: w[0],
            qpn: w[1] & 0xff_ffff,
            port: (w[1] >> 24) as u8,
        };
        d.encode()?;
        Ok(d)
    }
}

/// Offline linear work-transfer descriptor fields. `pt` is the PRM's raw
/// two-bit RX field. The codec assigns no posting or trigger semantics to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wtd {
    pub rx: Rx,
    pub tx: Tx,
    pub pt: u8,
    pub local_offset: u64,
    pub remote_offset: u64,
    pub qpn: u32,
}

/// Compact logical image only. The QPC register groups have holes between
/// them. Never copy this structure to MMIO or assume it is a WQ element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct WtdImage {
    pub static_words: [u32; 10],
    pub dynamic_words: [u32; 6],
    pub qpn: u32,
}

const _: () = {
    assert!(core::mem::size_of::<WtdImage>() == 68);
    assert!(core::mem::offset_of!(WtdImage, dynamic_words) == 40);
    assert!(core::mem::offset_of!(WtdImage, qpn) == 64);
};

impl Wtd {
    pub fn encode(self) -> Result<WtdImage, ProtoError> {
        let tx = self.tx.encode()?;
        let rx = self.rx.encode()?;
        let last = u64::from(self.tx.bytes - 1);
        if self.pt > 3
            || self.qpn >= 1 << 24
            || (self.tx.local + last)
                .checked_add(self.local_offset)
                .is_none()
            || (self.tx.remote + last)
                .checked_add(self.remote_offset)
                .is_none()
        {
            return Err(ProtoError::OutOfRange);
        }
        Ok(WtdImage {
            static_words: [
                rx[0] | (u32::from(self.pt) << 28),
                rx[1],
                rx[3],
                tx[0],
                tx[2],
                tx[3],
                tx[4],
                tx[5],
                tx[6],
                tx[7],
            ],
            dynamic_words: [
                rx[2],
                tx[1],
                self.local_offset as u32,
                (self.local_offset >> 32) as u32,
                self.remote_offset as u32,
                (self.remote_offset >> 32) as u32,
            ],
            qpn: self.qpn,
        })
    }

    pub fn decode(image: WtdImage) -> Result<Self, ProtoError> {
        let a = image.static_words;
        let b = image.dynamic_words;
        let w = Self {
            rx: Rx::decode([a[0] & !(3 << 28), a[1], b[0], a[2]])?,
            tx: Tx::decode([a[3], b[1], a[4], a[5], a[6], a[7], a[8], a[9]])?,
            pt: ((a[0] >> 28) & 3) as u8,
            local_offset: u64::from(b[2]) | u64::from(b[3]) << 32,
            remote_offset: u64::from(b[4]) | u64::from(b[5]) << 32,
            qpn: image.qpn,
        };
        w.encode()?;
        Ok(w)
    }
}
