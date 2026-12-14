// SPDX-License-Identifier: MIT OR Apache-2.0
//! Read-only V5 checks. All commands use the 4 KiB staging window.
//! The caller must wait for terminal retirement and the command ACK.
use crate::{ProtoError, tpc_indirect::Ctrl};

pub const COMPARE: u32 = 0x3550_4d43;
pub const TPC_REPORT: u32 = 0x3552_5054;
pub const CAP_TPC_PREFIX: u32 = 128;
pub const PREFIX_CAPS: u32 = super::PROGRAM_CAPS | CAP_TPC_PREFIX;
pub const TPC_PREFIX: u32 = 0x3558_5054;
pub const READ_PREFIX: u32 = 0x3558_5052;
pub const PREFIX_ALIGN: usize = 512;
pub const TPC_REPORT_COUNT: usize = 24;
pub const TPC_REPORT_BYTES: usize = 3092;

/// Compare the host staging page against the bound region-5 page in place.
pub fn compare_page(seq: u32) -> Result<[u32; 64], ProtoError> {
    let mut words = super::stage(seq)?;
    words[0] = COMPARE;
    Ok(words)
}

/// Collect the 24 physical compute TPC control blocks after queue retirement.
pub fn tpc_report(seq: u32) -> Result<[u32; 64], ProtoError> {
    let mut words = super::stage(seq)?;
    words[0] = TPC_REPORT;
    Ok(words)
}

/// Copy a strict prefix of one 4 KiB HBM page into the host staging
/// slot. Preload the expected suffix in the slot before publication.
/// Firmware independently compares all 4 KiB of both mappings before ACK.
pub fn read_prefix(seq: u32, bytes: usize) -> Result<[u32; 64], ProtoError> {
    if !(PREFIX_ALIGN..4096).contains(&bytes) || !bytes.is_multiple_of(PREFIX_ALIGN) {
        return Err(ProtoError::OutOfRange);
    }
    let mut words = super::stage(seq)?;
    words[0] = READ_PREFIX;
    words[2] = bytes as u32;
    Ok(words)
}

/// Collect a nonempty strict prefix of the physical compute TPCs.
/// Callers must verify all remaining workers independently after retirement.
pub fn tpc_prefix(seq: u32, count: usize) -> Result<[u32; 64], ProtoError> {
    if !(1..TPC_REPORT_COUNT).contains(&count) {
        return Err(ProtoError::OutOfRange);
    }
    let mut words = super::stage(seq)?;
    words[0] = TPC_PREFIX;
    words[2] = count as u32;
    Ok(words)
}

/// Number of bytes through the last generation word, including framing.
pub fn tpc_report_bytes(count: usize) -> Result<usize, ProtoError> {
    if !(1..=TPC_REPORT_COUNT).contains(&count) {
        return Err(ProtoError::OutOfRange);
    }
    Ok(20 + count * core::mem::size_of::<Ctrl>())
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TpcReport {
    pub magic: u32,
    pub seq: u32,
    pub count: u32,
    pub ctrl_bytes: u32,
    pub controls: [Ctrl; TPC_REPORT_COUNT],
    pub end_seq: u32,
}

const _: () = {
    assert!(core::mem::offset_of!(TpcReport, controls) == 16);
    assert!(core::mem::offset_of!(TpcReport, end_seq) == 3088);
    assert!(core::mem::size_of::<TpcReport>() == TPC_REPORT_BYTES);
    assert!(TPC_REPORT_BYTES <= 4096);
};

impl TpcReport {
    /// Validate the framing. The owner checks the identities, counters,
    /// pool metadata, generations and advancing heartbeats against live state.
    pub fn decode(data: &[u8], seq: u32) -> Result<Self, ProtoError> {
        Self::decode_frame(data, seq, TPC_REPORT_COUNT, TPC_REPORT)
    }

    /// Decode only a TPX5 frame with the exact requested count. Entries
    /// outside that prefix are zero and carry no completion evidence.
    pub fn decode_prefix(data: &[u8], seq: u32, count: usize) -> Result<Self, ProtoError> {
        if !(1..TPC_REPORT_COUNT).contains(&count) {
            return Err(ProtoError::OutOfRange);
        }
        Self::decode_frame(data, seq, count, TPC_PREFIX)
    }

    fn decode_frame(data: &[u8], seq: u32, count: usize, magic: u32) -> Result<Self, ProtoError> {
        let expected = tpc_report_bytes(count)?;
        if data.len() != expected {
            return Err(ProtoError::InvalidSize {
                expected,
                actual: data.len(),
            });
        }
        let word = |i: usize| {
            let b = &data[i * 4..];
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        };
        if seq == 0
            || word(0) != magic
            || word(1) != seq
            || word(2) != count as u32
            || word(3) != 128
            || word(expected / 4 - 1) != seq
        {
            return Err(ProtoError::OutOfRange);
        }
        let controls = core::array::from_fn(|index| {
            if index >= count {
                return Ctrl::default();
            }
            let w = |i: usize| word(4 + index * 32 + i);
            Ctrl {
                magic: w(0),
                abi: w(1),
                caps: w(2),
                state: w(3),
                fault: w(4),
                arc: w(5),
                rank: w(6),
                heartbeat: w(7),
                seq: w(8),
                ack: w(9),
                page: w(10),
                pool_lo: w(11),
                pool_hi: w(12),
                pool_bytes: w(13),
                dispatched: w(14),
                patched: w(15),
                ecr: w(16),
                eret: w(17),
                efa: w(18),
                erstatus: w(19),
                last_src_off: w(20),
                last_dst_off: w(21),
                last_rows: w(22),
                last_generation: w(23),
                reserved: core::array::from_fn(|i| w(24 + i)),
            }
        });
        if controls.iter().any(|c| c.reserved != [0; 8]) {
            return Err(ProtoError::OutOfRange);
        }
        Ok(Self {
            magic: word(0),
            seq,
            count: word(2),
            ctrl_bytes: word(3),
            controls,
            end_seq: seq,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_prefix_is_a_strict_whole_burst_subrange() {
        assert!(read_prefix(0, 512).is_err());
        assert!(read_prefix(9, usize::MAX).is_err());
        for n in 0..=4097 {
            let valid = n > 0 && n < 4096 && n % 512 == 0;
            let result = read_prefix(9, n);
            assert_eq!(result.is_ok(), valid);
            if let Ok(w) = result {
                assert_eq!((w[0], w[1], w[2], w[63]), (READ_PREFIX, 9, n as u32, 9));
                assert_eq!(w[3..63], [0; 60]);
            }
        }
    }

    #[test]
    fn prefix_requires_exact_count_identity_and_length() {
        assert_eq!(PREFIX_CAPS, 255);
        assert_eq!(tpc_report_bytes(24), Ok(TPC_REPORT_BYTES));
        for n in [0, 24, 25, usize::MAX] {
            assert!(tpc_prefix(3, n).is_err());
            assert!(TpcReport::decode_prefix(&[], 3, n).is_err());
        }
        assert!(tpc_prefix(0, 1).is_err());
        for n in 1..24 {
            let w = tpc_prefix(3, n).unwrap();
            assert_eq!((w[0], w[1], w[2], w[63]), (TPC_PREFIX, 3, n as u32, 3));
            assert_eq!(w[3..63], [0; 60]);
            let mut full = [0; TPC_REPORT_BYTES];
            let len = tpc_report_bytes(n).unwrap();
            let b = &mut full[..len];
            for (i, v) in [
                (0, TPC_PREFIX),
                (4, 3),
                (8, n as u32),
                (12, 128),
                (len - 4, 3),
            ] {
                b[i..i + 4].copy_from_slice(&v.to_le_bytes());
            }
            b[len - 132] = 11;
            let r = TpcReport::decode_prefix(b, 3, n).unwrap();
            assert_eq!(r.controls[n - 1].magic, 11);
            assert_eq!(r.controls[n].magic, 0);
            assert!(TpcReport::decode_prefix(&b[..len - 4], 3, n).is_err());
            assert!(TpcReport::decode_prefix(b, 4, n).is_err());
            assert!(TpcReport::decode_prefix(b, 3, n + 1).is_err());
            for i in [0, 4, 8, 12, len - 5, len - 4] {
                b[i] ^= 1;
                assert!(TpcReport::decode_prefix(b, 3, n).is_err());
                b[i] ^= 1;
            }
            assert!(TpcReport::decode(&full, 3).is_err());
        }
    }

    #[test]
    fn read_only_command_frames_are_generation_bound() {
        for (cmd, op) in [
            (compare_page as fn(u32) -> _, COMPARE),
            (tpc_report, TPC_REPORT),
        ] {
            assert!(cmd(0).is_err());
            let w = cmd(33).unwrap();
            assert_eq!((w[0], w[1], w[63]), (op, 33, 33));
            assert_eq!(w[2..63], [0; 61]);
        }
        let mut bytes = [0; TPC_REPORT_BYTES];
        for (i, v) in [(0, TPC_REPORT), (4, 31), (8, 24), (12, 128), (3088, 31)] {
            bytes[i..i + 4].copy_from_slice(&v.to_le_bytes());
        }
        assert!(TpcReport::decode(&bytes, 31).is_ok());
        assert!(TpcReport::decode(&bytes, 32).is_err());
        assert!(TpcReport::decode(&bytes[..3088], 31).is_err());
        for i in [0, 4, 8, 12, 112, 3087, 3088] {
            bytes[i] ^= 1;
            assert!(TpcReport::decode(&bytes, 31).is_err());
            bytes[i] ^= 1;
        }
    }
}
