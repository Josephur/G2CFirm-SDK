// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::{ProtoError, window::Window};
pub const CAP_RING: u32 = 4;
pub const CAP_STREAM: u32 = 8;
pub const CAP_STREAM_EXT: u32 = 16;
pub const STREAM_MAGIC: u32 = 0x33445247;
pub const STREAM_EXT_MAGIC: u32 = 0x34445247;
pub const STREAM_MAX_REPEAT: u32 = 1024;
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
    /// One gated HBM copy per step, advancing only the source (up to 64 repeats,
    /// legacy `LOOP_CAPS` image). The entire source extent, including padding,
    /// must be disjoint from the destination.
    pub fn encode_stream(self, seq: u32, stride: u32) -> Result<[u32; 148], ProtoError> {
        let w = self.encode(seq)?;
        self.finish_strided(w, STREAM_MAGIC, stride)
    }

    /// One gated descriptor repeated up to [`STREAM_MAX_REPEAT`] (1024) times
    /// at fixed source and destination addresses (`G2CF_EDMA_STREAM=1`,
    /// `STREAM_CAPS`). Supports H2S, S2H, and H2H; rejects ungated rings,
    /// multi-entry rings, paired entries, and host windows.
    pub fn encode_gated_stream(self, seq: u32) -> Result<[u32; 148], ProtoError> {
        self.encode_checked(seq, STREAM_EXT_MAGIC, STREAM_MAX_REPEAT, true)
    }

    /// One gated HBM-to-HBM copy repeated up to [`STREAM_MAX_REPEAT`] (1024)
    /// times while advancing the source by `stride` bytes per step
    /// (`G2CF_EDMA_STREAM=1`, `STREAM_CAPS`). The entire source extent,
    /// including padding, must fit in `hbm` without overflow and be disjoint
    /// from the destination.
    pub fn encode_strided_stream(self, seq: u32, stride: u32) -> Result<[u32; 148], ProtoError> {
        let w = self.encode_checked(seq, STREAM_EXT_MAGIC, STREAM_MAX_REPEAT, true)?;
        self.finish_strided(w, STREAM_EXT_MAGIC, stride)
    }

    fn finish_strided(
        self,
        mut w: [u32; 148],
        magic: u32,
        stride: u32,
    ) -> Result<[u32; 148], ProtoError> {
        let err = ProtoError::OutOfRange;
        let [d] = self.entries else {
            return Err(err);
        };
        let length = stride
            .checked_mul(self.repeat - 1)
            .and_then(|offset| offset.checked_add(d.bytes))
            .ok_or(err)?;
        let src_end = d.src.checked_add(u64::from(length)).ok_or(err)?;
        let dst_end = d.dst.checked_add(u64::from(d.bytes)).ok_or(err)?;
        if self.gate.is_none()
            || d.flags != H2H
            || stride == 0
            || stride < d.bytes
            || !stride.is_multiple_of(self.hbm.alignment)
            || !self.hbm.contains(d.src, length)
            || (d.dst < src_end && d.src < dst_end)
        {
            return Err(err);
        }
        w[0] = magic;
        w[6] = stride;
        Ok(w)
    }

    pub fn encode(self, seq: u32) -> Result<[u32; 148], ProtoError> {
        self.encode_checked(seq, RING_MAGIC, 64, false)
    }

    fn encode_checked(
        self,
        seq: u32,
        magic: u32,
        gate_limit: u32,
        single_gated: bool,
    ) -> Result<[u32; 148], ProtoError> {
        let err = ProtoError::OutOfRange;
        if seq == 0
            || self.entries.is_empty()
            || self.entries.len() > 16
            || (single_gated && (self.entries.len() != 1 || self.gate.is_none()))
            || !(1..=4096).contains(&self.repeat)
            || self.initial > 32767
            || !self.hbm.valid(0)
            || (self.sram != Window::default() && !self.sram.valid(1))
            || self.host != Window::default()
            || self
                .gate
                .is_some_and(|g| g >= 32768 || g == self.entries[0].sob || self.repeat > gate_limit)
        {
            return Err(err);
        }
        let mut w = [0; 148];
        w[..8].copy_from_slice(&[
            magic,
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
        let mut total = 0u32;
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
                || d.bytes == 0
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
                    x < y.saturating_add(e.bytes.into()) && y < x.saturating_add(d.bytes.into())
                };
                if e.flags != dir
                    || overlaps(d.dst, e.src)
                    || overlaps(d.dst, e.dst)
                    || overlaps(d.src, e.dst)
                {
                    return Err(err);
                }
            }
            total = total.checked_add(d.delta).ok_or(err)?;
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
        if total > 32767
            || total
                .checked_mul(self.repeat)
                .and_then(|n| self.initial.checked_add(n))
                .is_none_or(|n| n > 32767)
        {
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

    #[test]
    fn extended_gated_stream_up_to_1024_preserves_legacy_bounds() {
        let base = 0x1001_6000_ffff_ff80;
        let sram = 0x1000_ffff_fd00_0000;
        let d_h2h = Descriptor {
            src: base,
            dst: base + 1024 * 384,
            bytes: 384,
            flags: H2H,
            sob: 16899,
            delta: 1,
        };
        let r = Ring {
            repeat: STREAM_MAX_REPEAT,
            initial: 0,
            gate: Some(16898),
            hbm: Window {
                base,
                bytes: 1025 * 384,
                alignment: 128,
            },
            sram: Window {
                base: sram,
                bytes: 4096,
                alignment: 128,
            },
            host: Window::default(),
            entries: &[d_h2h],
        };

        // Legacy encoders strictly preserve the 64-repeat gated cap.
        assert!(r.encode(4).is_err());
        assert!(r.encode_stream(4, 384).is_err());
        assert!(Ring { repeat: 65, ..r }.encode(4).is_err());
        assert!(Ring { repeat: 65, ..r }.encode_stream(4, 384).is_err());
        assert_eq!(Ring { repeat: 64, ..r }.encode(4).unwrap()[0], RING_MAGIC);
        assert_eq!(
            Ring { repeat: 64, ..r }.encode_stream(4, 384).unwrap()[0],
            STREAM_MAGIC
        );

        // Extended fixed single-descriptor gated stream (repeat 1..=1024, H2H / H2S / S2H).
        let w_fixed = r.encode_gated_stream(5).unwrap();
        assert_eq!(
            &w_fixed[..8],
            &[STREAM_EXT_MAGIC, 5, 1, 1024, 0, 16899, 0, 5]
        );
        for (flags, src, dst) in [
            (crate::edma::H2S, base, sram),
            (crate::edma::S2H, sram, base),
        ] {
            let d = Descriptor {
                src,
                dst,
                bytes: 256,
                flags,
                sob: 16899,
                delta: 1,
            };
            let w = Ring { entries: &[d], ..r }.encode_gated_stream(6).unwrap();
            assert_eq!(&w[..8], &[STREAM_EXT_MAGIC, 6, 1, 1024, 0, 16899, 0, 6]);
            // Strided extended stream is strictly H2H.
            assert!(
                Ring { entries: &[d], ..r }
                    .encode_strided_stream(6, 256)
                    .is_err()
            );
        }

        // Extended strided H2H gated stream crossing 4 GiB boundary.
        let w_strided = r.encode_strided_stream(7, 384).unwrap();
        assert_eq!(
            &w_strided[..8],
            &[STREAM_EXT_MAGIC, 7, 1, 1024, 0, 16899, 384, 7]
        );

        // Exact SOB completion boundary: 1023 + 31 * 1024 == 32767 (ok), +1 -> 32768 (err).
        let exact_sob = Ring {
            initial: 1023,
            entries: &[Descriptor { delta: 31, ..d_h2h }],
            ..r
        };
        assert!(exact_sob.encode_gated_stream(8).is_ok());
        assert!(exact_sob.encode_strided_stream(8, 384).is_ok());
        assert!(
            Ring {
                initial: 1024,
                ..exact_sob
            }
            .encode_gated_stream(8)
            .is_err()
        );
        assert!(
            Ring {
                entries: &[Descriptor { delta: 32, ..d_h2h }],
                ..r
            }
            .encode_gated_stream(8)
            .is_err()
        );

        // Bounds, overflow, overlap, and unrestricted-mode rejections.
        assert!(Ring { repeat: 0, ..r }.encode_gated_stream(9).is_err());
        assert!(Ring { repeat: 1025, ..r }.encode_gated_stream(9).is_err());
        assert!(
            Ring { repeat: 1025, ..r }
                .encode_strided_stream(9, 384)
                .is_err()
        );
        assert!(Ring { gate: None, ..r }.encode_gated_stream(9).is_err());
        assert!(
            Ring { gate: None, ..r }
                .encode_strided_stream(9, 384)
                .is_err()
        );
        assert!(
            Ring {
                gate: Some(d_h2h.sob),
                ..r
            }
            .encode_gated_stream(9)
            .is_err()
        );
        assert!(
            Ring {
                entries: &[d_h2h, d_h2h],
                ..r
            }
            .encode_gated_stream(9)
            .is_err()
        );
        assert!(
            Ring {
                entries: &[Descriptor {
                    flags: PAIR | H2H,
                    ..d_h2h
                }],
                ..r
            }
            .encode_gated_stream(9)
            .is_err()
        );
        assert!(
            Ring {
                entries: &[Descriptor {
                    flags: HOST_TO_HBM,
                    ..d_h2h
                }],
                ..r
            }
            .encode_gated_stream(9)
            .is_err()
        );
        assert!(r.encode_strided_stream(9, 0).is_err());
        assert!(r.encode_strided_stream(9, 256).is_err());
        assert!(r.encode_strided_stream(9, 385).is_err());
        assert!(r.encode_strided_stream(9, 512).is_err());
        assert!(r.encode_strided_stream(9, u32::MAX - 127).is_err());
        // Exact u32 overflow check: 1023 * 0x0040_0000 + 0x0040_0000 == 2^32.
        let huge_hbm = Window {
            base: 0x1001_6000_0000_0000,
            bytes: u32::MAX - 127,
            alignment: 128,
        };
        assert!(
            Ring {
                hbm: huge_hbm,
                entries: &[Descriptor {
                    src: huge_hbm.base,
                    dst: huge_hbm.base + 0x8000_0000,
                    bytes: 0x0040_0000,
                    ..d_h2h
                }],
                ..r
            }
            .encode_strided_stream(9, 0x0040_0000)
            .is_err()
        );
        // Destination overlapping the 1024th source slice must fail.
        assert!(
            Ring {
                entries: &[Descriptor {
                    dst: d_h2h.dst - 128,
                    ..d_h2h
                }],
                ..r
            }
            .encode_strided_stream(9, 384)
            .is_err()
        );
    }
}
