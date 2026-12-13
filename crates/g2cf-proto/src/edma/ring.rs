// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::{ProtoError, window::Window};
pub const CAP_RING: u32 = 4;
pub const CAP_STREAM: u32 = 8;
pub const STREAM_MAGIC: u32 = 0x33445247;
pub const MODE_RING: u32 = 2;
pub const RING_MAGIC: u32 = 0x32445247;
pub const PAIR: u32 = 8;
pub const H2H: u32 = 2;
pub const HOST_TO_HBM: u32 = 3;
pub const HBM_TO_HOST: u32 = 4;
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Descriptor {
    pub src: u64,
    pub dst: u64,
    pub bytes: u32,
    pub flags: u32,
    pub sob: u32,
    pub delta: u32,
}
#[derive(Clone, Copy, Debug)]
pub struct Ring<'a> {
    pub repeat: u32,
    pub initial: u32,
    /// Global ticket SOB, distinct from the completion SOB.
    pub gate: Option<u32>,
    pub hbm: Window,
    pub sram: Window,
    pub host: Window,
    pub entries: &'a [Descriptor],
}
impl Ring<'_> {
    /// One gated HBM copy per step, advancing only the source. The entire
    /// source extent, including padding, must be disjoint from the destination.
    pub fn encode_stream(self, seq: u32, stride: u32) -> Result<[u32; 148], ProtoError> {
        let mut w = self.encode(seq)?;
        let err = ProtoError::OutOfRange;
        let [d] = self.entries else {
            return Err(err);
        };
        let length = stride
            .checked_mul(self.repeat - 1)
            .and_then(|offset| offset.checked_add(d.bytes))
            .ok_or(err)?;
        if self.gate.is_none()
            || d.flags != H2H
            || stride < d.bytes
            || !stride.is_multiple_of(self.hbm.alignment)
            || !self.hbm.contains(d.src, length)
            || (d.dst < d.src + u64::from(length) && d.src < d.dst + u64::from(d.bytes))
        {
            return Err(err);
        }
        w[0] = STREAM_MAGIC;
        w[6] = stride;
        Ok(w)
    }

    pub fn encode(self, seq: u32) -> Result<[u32; 148], ProtoError> {
        let err = ProtoError::OutOfRange;
        if seq == 0
            || self.entries.is_empty()
            || self.entries.len() > 16
            || !(1..=4096).contains(&self.repeat)
            || self.initial > 32767
            || !self.hbm.valid(0)
            || (self.sram != Window::default() && !self.sram.valid(1))
            || self.host != Window::default()
            || self
                .gate
                .is_some_and(|g| g >= 32768 || g == self.entries[0].sob || self.repeat > 64)
        {
            return Err(err);
        }
        let mut w = [0; 148];
        w[..8].copy_from_slice(&[
            RING_MAGIC,
            seq,
            self.entries.len() as u32,
            self.repeat,
            self.initial,
            self.gate.map_or(0, |x| x + 1),
            0,
            seq,
        ]);
        w[8..12].copy_from_slice(&self.hbm.words());
        w[12..16].copy_from_slice(&self.sram.words());
        let mut total = 0;
        for (i, &d) in self.entries.iter().enumerate() {
            let dir = d.flags & 7;
            let (a, b) = match dir {
                0 => (self.hbm, self.sram),
                1 => (self.sram, self.hbm),
                2 => (self.hbm, self.hbm),
                // PCIe traffic must use PDMA. HBW transfer engines reject host VAs.
                HOST_TO_HBM | HBM_TO_HOST => return Err(err),
                _ => return Err(err),
            };
            if d.flags > 15
                || d.sob >= 32768
                || d.sob != self.entries[0].sob
                || !(1..=32767).contains(&d.delta)
                || d.bytes % 128 != 0
                || !a.contains(d.src, d.bytes)
                || !b.contains(d.dst, d.bytes)
                || d.src.abs_diff(d.dst) < d.bytes.into()
            {
                return Err(err);
            }
            if d.flags & PAIR != 0 {
                let e = self.entries.get(i + 1).ok_or(err)?;
                let overlaps = |x: u64, y: u64| {
                    x < y.saturating_add(e.bytes.into()) && y < x + u64::from(d.bytes)
                };
                if e.flags != dir
                    || overlaps(d.dst, e.src)
                    || overlaps(d.dst, e.dst)
                    || overlaps(d.src, e.dst)
                {
                    return Err(err);
                }
            }
            total += d.delta;
            w[20 + i * 8..28 + i * 8].copy_from_slice(&[
                d.src as u32,
                (d.src >> 32) as u32,
                d.dst as u32,
                (d.dst >> 32) as u32,
                d.bytes,
                d.flags,
                d.sob,
                d.delta,
            ]);
        }
        if total > 32767 || self.initial + total * self.repeat > 32767 {
            return Err(err);
        }
        Ok(w)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wire_and_pair() {
        assert_eq!(core::mem::size_of::<Descriptor>(), 32);
        assert_eq!(core::mem::offset_of!(Descriptor, sob), 24);
        let base = 0x1001_6000_2000_0000;
        let d = Descriptor {
            src: base,
            dst: base + 256,
            bytes: 128,
            flags: H2H,
            sob: 1234,
            delta: 3,
        };
        let r = Ring {
            repeat: 2,
            initial: 0,
            gate: Some(20),
            hbm: Window {
                base,
                bytes: 512,
                alignment: 128,
            },
            sram: Window::default(),
            host: Window::default(),
            entries: &[d],
        };
        let w = r.encode(1).unwrap();
        assert_eq!((w.len() * 4, w[26], w[27]), (592, 1234, 3));
        let pair = Descriptor {
            flags: PAIR | H2H,
            ..d
        };
        for bad in [
            pair,
            Descriptor {
                flags: HOST_TO_HBM,
                ..d
            },
            Descriptor {
                flags: HBM_TO_HOST,
                ..d
            },
            Descriptor { src: base + 1, ..d },
            Descriptor {
                dst: base + 512,
                ..d
            },
            Descriptor { bytes: 127, ..d },
            Descriptor { sob: 20, ..d },
            Descriptor { delta: 20000, ..d },
        ] {
            assert!(
                Ring {
                    entries: &[bad],
                    ..r
                }
                .encode(1)
                .is_err()
            );
        }
        assert!(
            Ring {
                entries: &[pair, d],
                ..r
            }
            .encode(1)
            .is_err()
        );
        assert!(
            Ring {
                entries: &[
                    pair,
                    Descriptor {
                        dst: base + 384,
                        ..d
                    }
                ],
                ..r
            }
            .encode(1)
            .is_ok()
        );
    }

    #[test]
    fn hbm_stream_one_gated_copy_per_step() {
        let base = 0x1001_6000_ffff_ff80;
        let d = Descriptor {
            src: base,
            dst: base + 64 * 384,
            bytes: 384,
            flags: H2H,
            sob: 1,
            delta: 1,
        };
        let r = Ring {
            repeat: 64,
            initial: 0,
            gate: Some(0),
            hbm: Window {
                base,
                bytes: 65 * 384,
                alignment: 128,
            },
            sram: Window::default(),
            host: Window::default(),
            entries: &[d],
        };
        let w = r.encode_stream(3, 384).unwrap();
        assert_eq!(&w[..8], &[STREAM_MAGIC, 3, 1, 64, 0, 1, 384, 3]);
        assert_eq!(r.encode(3).unwrap()[6], 0);
        for bad in [0, 256, 385, 512, u32::MAX - 127] {
            assert!(r.encode_stream(3, bad).is_err());
        }
        assert!(Ring { gate: None, ..r }.encode_stream(3, 384).is_err());
        assert!(
            Ring {
                entries: &[d, d],
                ..r
            }
            .encode_stream(3, 384)
            .is_err()
        );
        assert!(
            Ring {
                entries: &[Descriptor {
                    dst: d.dst - 128,
                    ..d
                }],
                ..r
            }
            .encode_stream(3, 384)
            .is_err()
        );
    }
}
