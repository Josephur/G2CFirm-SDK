// SPDX-License-Identifier: MIT OR Apache-2.0
//! Optional G2R1 drained MME reports. The existing G2M1 control block,
//! required Compact capabilities and configuration protocol do not change.
use super::*;

/// Extra bit in the live G2M1 capabilities on **both** engines.
pub const CAP_REPORTS: u32 = 1 << 9;
pub const MAGIC: u32 = 0x3152_3247;
pub const ABI: u32 = 1;
pub const DCCM_OFF: u32 = 0x2480;
pub const PORT_BYTES: usize = 64;
pub const RECORD_BYTES: usize = 256;
pub const PAIR_BYTES: usize = 512;
pub const ALIGN: u64 = 128;
/// A refused request sets this bit in ack. Requests never wrap or set it.
pub const ERROR: u32 = 1 << 31;

/// Host owns only the immutable destination (base_lo, base_hi, bytes)
/// and the request sequence, published last. Poll both acknowledgements.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PortV1 {
    pub magic: u32,
    pub abi_version: u32,
    pub seq: u32,
    pub ack: u32,
    pub base_lo: u32,
    pub base_hi: u32,
    pub bytes: u32,
    pub status: u32,
    pub win_msb: u32,
    pub win_lsb: u32,
    pub win_ofs: u32,
    pub reserved: [u32; 5],
}

/// Engine 0 writes the first record and engine 1 writes the second.
/// Every variable control word is also written XORed with the request.
/// Always validate the complete pair against the outstanding request.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReportV1 {
    pub snapshot: G2cfMmeCtrlV1,
    pub seq: u32,
    pub inverse: u32,
    pub check: [u32; 30],
}

const _: () = {
    assert!(DCCM_OFF == G2CF_MME_CTRL_DCCM_OFF + G2CF_MME_CTRL_SIZE as u32);
    assert!(DCCM_OFF as usize + PORT_BYTES <= 0x2500);
    assert!(size_of::<PortV1>() == PORT_BYTES);
    assert!(offset_of!(PortV1, magic) == 0);
    assert!(offset_of!(PortV1, abi_version) == 4);
    assert!(offset_of!(PortV1, seq) == 8);
    assert!(offset_of!(PortV1, ack) == 12);
    assert!(offset_of!(PortV1, base_lo) == 16);
    assert!(offset_of!(PortV1, base_hi) == 20);
    assert!(offset_of!(PortV1, bytes) == 24);
    assert!(offset_of!(PortV1, status) == 28);
    assert!(offset_of!(PortV1, win_msb) == 32);
    assert!(offset_of!(PortV1, win_lsb) == 36);
    assert!(offset_of!(PortV1, win_ofs) == 40);
    assert!(offset_of!(PortV1, reserved) == 44);
    assert!(size_of::<ReportV1>() == RECORD_BYTES);
    assert!(size_of::<[ReportV1; 2]>() == PAIR_BYTES);
    assert!(offset_of!(ReportV1, snapshot) == 0);
    assert!(offset_of!(ReportV1, seq) == 128);
    assert!(offset_of!(ReportV1, inverse) == 132);
    assert!(offset_of!(ReportV1, check) == 136);
};

/// Validate the region-5 HBM1 window and the full two-record range.
/// The caller must separately prove exclusive ownership of the allocation.
pub fn validate_destination(base: u64, bytes: u64, window: [u32; 3]) -> Result<(), u32> {
    if !is_valid_user_hbm_va(base) {
        return Err(FAULT_BAD_HBM_PREFIX);
    }
    if bytes != PAIR_BYTES as u64
        || !base.is_multiple_of(ALIGN)
        || !(0x5000_0000..=0x6000_0000 - PAIR_BYTES as u32).contains(&(base as u32))
    {
        return Err(FAULT_TABLE_OOB);
    }
    if window != [(base >> 32) as u32, 5, 0] {
        return Err(FAULT_WIN_MISMATCH);
    }
    Ok(())
}

impl PortV1 {
    /// Decode the aligned DCCM words after volatile reads and LE conversion.
    pub fn from_words(w: [u32; PORT_BYTES / 4]) -> Self {
        Self {
            magic: w[0],
            abi_version: w[1],
            seq: w[2],
            ack: w[3],
            base_lo: w[4],
            base_hi: w[5],
            bytes: w[6],
            status: w[7],
            win_msb: w[8],
            win_lsb: w[9],
            win_ofs: w[10],
            reserved: [w[11], w[12], w[13], w[14], w[15]],
        }
    }

    /// Check a fresh port (no destination) or an idle installed port at
    /// the last completed sequence. A fresh port must have sequence zero.
    pub fn validate_idle(&self, base: u64, installed: bool, last: u32) -> Result<(), u32> {
        validate_destination(
            base,
            PAIR_BYTES as u64,
            [self.win_msb, self.win_lsb, self.win_ofs],
        )?;
        if self.magic != MAGIC
            || self.abi_version != ABI
            || last >= ERROR
            || (!installed && last != 0)
            || self.seq != last
            || self.ack != last
            || self.status != 0
            || self.reserved != [0; 5]
        {
            return Err(FAULT_BAD_MODE);
        }
        let expected = if installed {
            [base as u32, (base >> 32) as u32, PAIR_BYTES as u32]
        } else {
            [0; 3]
        };
        if [self.base_lo, self.base_hi, self.bytes] != expected {
            return Err(FAULT_TABLE_OOB);
        }
        Ok(())
    }
}

/// Validate both records together after the two matching DCCM acks and a
/// complete RX drain. Check the returned configuration, counters and cursor
/// against the exact submitted work before any subsequent publication.
pub fn decode_pair(bytes: &[u8], request: u32) -> Result<[G2cfMmeCtrlV1; 2], u32> {
    let cores = read_pair(bytes, request)?;
    validate_pair(&cores)?;
    Ok(cores)
}

/// Read two intact records of `request`, whatever state the engines report.
/// A record of a CPU exception is an error. Pass the result to
/// [validate_pair] before relying on it.
pub fn read_pair(bytes: &[u8], request: u32) -> Result<[G2cfMmeCtrlV1; 2], u32> {
    if bytes.len() != PAIR_BYTES || !(1..ERROR).contains(&request) {
        return Err(FAULT_BAD_MODE);
    }
    let mut cores = [G2cfMmeCtrlV1::default(); 2];
    let (left, right) = bytes.split_at(RECORD_BYTES);
    for (raw, ctrl) in [left, right].into_iter().zip(&mut cores) {
        if read_u32_le(raw, offset_of!(ReportV1, seq)) != request
            || read_u32_le(raw, offset_of!(ReportV1, inverse)) != !request
            || (8..G2CF_MME_CTRL_SIZE).step_by(4).any(|off| {
                read_u32_le(raw, off) ^ request != read_u32_le(raw, off + G2CF_MME_CTRL_SIZE)
            })
        {
            return Err(FAULT_BAD_MODE);
        }
        *ctrl = G2cfMmeCtrlV1::parse_verified(raw).map_err(|_| FAULT_BAD_MODE)?;
        if ctrl.caps & CAP_REPORTS == 0 {
            return Err(FAULT_BAD_MODE);
        }
        if ctrl.f_ecr | ctrl.f_eret | ctrl.f_efa | ctrl.f_erstatus != 0 {
            return Err(FAULT_EXCEPTION);
        }
    }
    Ok(cores)
}

/// Require two healthy engines with the same configuration.
pub fn validate_pair(cores: &[G2cfMmeCtrlV1; 2]) -> Result<(), u32> {
    validate_compact_pair(cores)?;
    if cores[0].caps != cores[1].caps || cores[0].cfg_seq != cores[1].cfg_seq {
        return Err(FAULT_BAD_MODE);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x1001_6000_5200_1800;
    const WIN: [u32; 3] = [0x1001_6000, 5, 0];

    fn controls() -> [G2cfMmeCtrlV1; 2] {
        core::array::from_fn(|i| G2cfMmeCtrlV1 {
            magic: G2CF_MME_MAGIC,
            abi_version: 1,
            caps: CAP_ALL | CAP_REPORTS,
            state: STATE_RUN,
            arc_num: 31 + i as u32,
            engine_index: i as u32,
            cfg_seq: 100,
            ack_seq: 100,
            heartbeat: 21 + i as u32,
            wd_seq: 123,
            patched_count: u32::MAX,
            skipped_count: 1,
            passthrough_count: 2,
            win_msb: 0x1001_6000,
            ..Default::default()
        })
    }

    fn records(cores: [G2cfMmeCtrlV1; 2], seq: u32) -> [u8; PAIR_BYTES] {
        let mut data = [0; PAIR_BYTES];
        let (left, right) = data.split_at_mut(256);
        for (ctrl, raw) in cores.iter().zip([left, right]) {
            let bytes = ctrl.to_le_bytes();
            raw[..128].copy_from_slice(&bytes);
            write_u32_le(raw, 128, seq);
            write_u32_le(raw, 132, !seq);
            for i in 2..32 {
                write_u32_le(raw, 128 + i * 4, read_u32_le(&bytes, i * 4) ^ seq);
            }
        }
        data
    }

    #[test]
    fn both_reports_must_match_the_published_compact_extensions() {
        let mut pair = controls();
        for core in &mut pair {
            core.caps |= profile::CAP_PROFILES | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES;
        }
        assert_eq!(decode_pair(&records(pair, 11), 11), Ok(pair));
        for bit in [CAP_COMPACT_SRAM_B, CAP_COMPACT_PITCHES] {
            let mut mixed = pair;
            mixed[1].caps &= !bit;
            assert_eq!(decode_pair(&records(mixed, 11), 11), Err(FAULT_BAD_MODE));
        }
    }

    #[test]
    fn report_port_is_exact_and_frozen() {
        let mut w = [0; 16];
        w[..2].copy_from_slice(&[MAGIC, ABI]);
        w[8..11].copy_from_slice(&WIN);
        assert_eq!(PortV1::from_words(w).validate_idle(BASE, false, 0), Ok(()));
        assert!(PortV1::from_words(w).validate_idle(BASE, true, 0).is_err());
        w[2..7].copy_from_slice(&[42, 42, BASE as u32, WIN[0], 512]);
        let p = PortV1::from_words(w);
        assert_eq!(p.validate_idle(BASE, true, 42), Ok(()));
        assert!(p.validate_idle(BASE, false, 42).is_err());
        assert!(p.validate_idle(BASE + 128, true, 42).is_err());
        for i in 0..16 {
            let mut damaged = w;
            damaged[i] ^= 1;
            assert!(
                PortV1::from_words(damaged)
                    .validate_idle(BASE, true, 42)
                    .is_err()
            );
        }
    }

    #[test]
    fn report_window_bounds_cover_the_second_core() {
        for lo in [0x5000_0000, 0x5fff_fe00] {
            assert_eq!(
                validate_destination(0x1001_6000_0000_0000 | lo, 512, WIN),
                Ok(())
            );
        }
        for addr in [
            BASE + 4,
            BASE - (1 << 28),
            BASE + (1 << 28),
            0x1001_6000_5fff_fe80,
            0x1001_6100_5200_0000,
            u64::MAX,
        ] {
            assert!(validate_destination(addr, 512, WIN).is_err());
        }
        for bytes in [0, 256, 508, 516, u64::MAX] {
            assert!(validate_destination(BASE, bytes, WIN).is_err());
        }
        for i in 0..3 {
            let mut win = WIN;
            win[i] += 1;
            assert_eq!(
                validate_destination(BASE, 512, win),
                Err(FAULT_WIN_MISMATCH)
            );
        }
    }

    #[test]
    fn every_bit_is_bound_to_the_request_or_a_constant() {
        let cores = controls();
        let mut data = records(cores, 27);
        assert_eq!(decode_pair(&data, 27), Ok(cores));
        for i in 0..PAIR_BYTES * 8 {
            let bit = 1 << (i % 8);
            data[i / 8] ^= bit;
            assert!(decode_pair(&data, 27).is_err(), "accepted bit {i}");
            data[i / 8] ^= bit;
        }
        assert!(decode_pair(&data[1..], 27).is_err());
        assert!(decode_pair(&[0; PAIR_BYTES + 1], 27).is_err());
        assert!(decode_pair(&data, 28).is_err());
        data.rotate_left(256);
        assert_eq!(decode_pair(&data, 27), Err(FAULT_BAD_ARC_NUM));
        data[..256].copy_from_slice(&records(cores, 28)[..256]);
        assert!(decode_pair(&data, 28).is_err());
        for seq in [0, ERROR, u32::MAX] {
            assert!(decode_pair(&records(cores, seq), seq).is_err());
        }
        assert_eq!(
            decode_pair(&records(cores, ERROR - 1), ERROR - 1),
            Ok(cores)
        );
    }

    #[test]
    fn valid_check_words_do_not_excuse_invalid_state() {
        let cases: [fn(&mut G2cfMmeCtrlV1); 12] = [
            |c| c.state = STATE_FAULT,
            |c| c.fault_code = FAULT_BAD_BUCKET,
            |c| c.ack_status = FAULT_BAD_MODE,
            |c| c.ack_seq += 1,
            |c| c.caps &= !CAP_REPORTS,
            |c| c.caps &= !CAP_COMPACT_BUCKETS,
            |c| c.arc_num = 30,
            |c| {
                c.cfg_seq += 1;
                c.ack_seq += 1;
            },
            |c| c.f_ecr = 1,
            |c| c.f_eret = 1,
            |c| c.f_efa = 1,
            |c| c.f_erstatus = 1,
        ];
        for i in 0..2 {
            for damage in cases {
                let mut cores = controls();
                damage(&mut cores[i]);
                assert!(decode_pair(&records(cores, 1), 1).is_err());
            }
        }
    }
}
