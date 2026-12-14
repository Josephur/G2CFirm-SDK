//! Gaudi2 management payloads. Tier B, kernel driver 1.24.2, cpucp_if.h,
//! common/{firmware_if,device,habanalabs_ioctl}.c and gaudi2/{gaudi2.c,gaudi2P.h}.
//! These decoders operate on the bytes following the 24-byte packet header.

use super::{CpucpPacket, CpucpPacketId as Id, CpucpPacketRc as Rc};
use crate::{
    ProtoError,
    comms::{LkdFwBinningInfo, VERSION_MAX_LEN},
    read_u16_le, read_u32_le, read_u64_le,
};
use core::mem::{offset_of, size_of};

/// The driver allocates sizeof(cpucp_array_data_packet) + 7*4, rounded to
/// 8 bytes. The flexible array starts at byte 28, before the C tail padding.
pub const MSI_TYPES: usize = 7;
pub const MSI_BYTES: usize = 40;
pub const MEMORY_BYTES: usize = 32;
pub const DRIVER_BYTES: usize = VERSION_MAX_LEN * 3;
pub const GENERIC_MAX_BYTES: usize = 1 << 20;
pub const HBM_ROW_BYTES: usize = 8;

/// Supported Gaudi2 binning profile for both the preboot descriptor and
/// CPUCP INFO. Returns physical HBM bytes. Tier B, 1.24.2 gaudi2.c,
/// set_number_of_functional_hbms, gaudi2_set_*_binning_masks and the
/// eDMA/XBAR-to-HBM maps. Mask widths come from cpucp_if.h and gaudi2P.h.
pub fn gaudi2_dram_bytes(b: &LkdFwBinningInfo) -> Result<u64, ProtoError> {
    if b.dram_mask > 0x3f
        || b.dram_mask.count_ones() > 1
        || b.tpc_mask_h != 0
        || b.tpc_mask_l > 0x1ff_ffff
        || b.tpc_mask_l.count_ones() > 1
        || b.dec_mask > 0x3ff
        || b.dec_mask.count_ones() > 1
        || b.rot_mask > 3
        || b.nic_mask > 0xff_ffff
        || b.mme_mask_h != 0
        || b.mme_mask_l > 0x0fff_ffff
        || b.edma_mask > 0xff
        || b.edma_mask.count_ones() > 1
        || b.xbar_mask > 0xf
        || b.xbar_mask.count_ones() > 1
        || b.reserved0 != 0
        || b.reserved1 != [0; 8]
    {
        return Err(ProtoError::OutOfRange);
    }
    let mut clusters = b.dram_mask;
    if b.edma_mask != 0 {
        let id = b.edma_mask.trailing_zeros() as usize;
        clusters |= 1 << [0, 2, 1, 3, 2, 4, 3, 5][id];
    }
    if b.xbar_mask != 0 {
        let id = b.xbar_mask.trailing_zeros() as usize;
        clusters |= 1 << [0, 1, 4, 5][id];
    }
    if clusters.count_ones() > 1 {
        return Err(ProtoError::OutOfRange);
    }
    Ok((6 - u64::from(b.dram_mask.count_ones())) * (16u64 << 30))
}

impl Id {
    /// Sizes of the supported queue requests. Unknown extensions must be
    /// implemented explicitly before a server reads beyond the base header.
    pub const fn request_bytes(self) -> usize {
        size_of::<CpucpPacket>()
            + match self {
                Self::MsiInfoSet => MSI_BYTES,
                Self::MemoryConsumptionSet => MEMORY_BYTES,
                Self::DriverVersionSet => DRIVER_BYTES,
                _ => 0,
            }
    }
}

/// Host MSI-X indices. They are not device interrupt-controller SPI numbers.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct Gaudi2Msi {
    pub event_queue: u32,
    pub event_queue_error: u32,
}

impl Gaudi2Msi {
    // Event 0, 20 decoder IRQs, completion, 24 NIC ports, TPC assertion, EQ error.
    pub const DRIVER: Self = Self {
        event_queue: 0,
        event_queue_error: 47,
    };

    pub fn decode(payload: &[u8]) -> Result<Self, Rc> {
        if payload.len() != MSI_BYTES
            || read_u32_le(payload, 0) != MSI_TYPES as u32
            || read_u32_le(payload, 4) != Self::DRIVER.event_queue
            || payload[8..28].iter().any(|b| *b != 0xff)
            || read_u32_le(payload, 28) != Self::DRIVER.event_queue_error
            || payload[32..].iter().any(|b| *b != 0)
        {
            return Err(Rc::InvalidParams);
        }
        Ok(Self::DRIVER)
    }
}

/// Little-endian KMD report in bytes and seconds, including driver-reserved memory.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[repr(C)]
pub struct MemoryConsumption {
    pub total_mem: u64,
    pub free_mem: u64,
    pub used_mem: u64,
    pub timestamp_sec: u64,
}

impl MemoryConsumption {
    pub fn decode(payload: &[u8]) -> Result<Self, Rc> {
        if payload.len() != MEMORY_BYTES {
            return Err(Rc::InvalidParams);
        }
        let report = Self {
            total_mem: read_u64_le(payload, 0),
            free_mem: read_u64_le(payload, 8),
            used_mem: read_u64_le(payload, 16),
            timestamp_sec: read_u64_le(payload, 24),
        };
        if report.total_mem == 0
            || report.free_mem.checked_add(report.used_mem) != Some(report.total_mem)
        {
            return Err(Rc::InvalidParams);
        }
        Ok(report)
    }
}

/// Driver fields arrive as three fixed-size, zero-padded C strings. The
/// 1.24.2 driver supplies "N/A" for both unused version slots.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[repr(C)]
pub struct DriverVersions {
    pub lkd: [u8; VERSION_MAX_LEN],
    pub rdma: [u8; VERSION_MAX_LEN],
    pub reserved: [u8; VERSION_MAX_LEN],
}

impl DriverVersions {
    pub fn decode(payload: &[u8]) -> Result<Self, Rc> {
        fn field(s: &[u8]) -> Result<[u8; VERSION_MAX_LEN], Rc> {
            let end = s.iter().position(|b| *b == 0).ok_or(Rc::InvalidParams)?;
            if end == 0
                || !s[..end].iter().all(|b| (0x20..=0x7e).contains(b))
                || s[end..].iter().any(|b| *b != 0)
            {
                return Err(Rc::InvalidParams);
            }
            s.try_into().map_err(|_| Rc::InvalidParams)
        }
        if payload.len() != DRIVER_BYTES {
            return Err(Rc::InvalidParams);
        }
        Ok(Self {
            lkd: field(&payload[..VERSION_MAX_LEN])?,
            rdma: field(&payload[VERSION_MAX_LEN..2 * VERSION_MAX_LEN])?,
            reserved: field(&payload[2 * VERSION_MAX_LEN..])?,
        })
    }
}

/// CPUCP_PKT_VAL_* encoding. Host logging metadata only, never a trusted clock.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct HostTime {
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
}

impl HostTime {
    pub fn decode(raw: u64) -> Result<Self, Rc> {
        let year = (raw & 0xfff) as u16;
        let month = ((raw >> 12) & 15) as u8;
        let day = ((raw >> 16) & 31) as u8;
        let hour = ((raw >> 21) & 31) as u8;
        let minute = ((raw >> 26) & 63) as u8;
        let second = ((raw >> 32) & 63) as u8;
        let leap_year =
            year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
        let days = match month {
            2 if leap_year => 29,
            2 => 28,
            4 | 6 | 9 | 11 => 30,
            1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
            _ => 0,
        };
        if raw >> 38 != 0
            || year == 0
            || day == 0
            || day > days
            || hour > 23
            || minute > 59
            || second > 59
        {
            return Err(Rc::InvalidParams);
        }
        Ok(Self {
            year,
            month,
            day,
            hour,
            minute,
            second,
        })
    }
}

/// One cpucp_hbm_row_info, the exact allocation in hl_fw_dram_replaced_row_get.
/// This is a reported past replacement. No operation on an HBM device is implied.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[repr(C)]
pub struct HbmRow {
    pub hbm_idx: u8,
    pub pc: u8,
    pub sid: u8,
    pub bank_idx: u8,
    pub row_addr: u16,
    pub cause: HbmCause,
    pad: u8,
}

#[repr(u8)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum HbmCause {
    DoubleEcc = 0,
    MultipleSingleEcc = 1,
}

impl HbmRow {
    pub const fn new(
        hbm_idx: u8,
        pc: u8,
        sid: u8,
        bank_idx: u8,
        row_addr: u16,
        cause: HbmCause,
    ) -> Self {
        Self {
            hbm_idx,
            pc,
            sid,
            bank_idx,
            row_addr,
            cause,
            pad: 0,
        }
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, Rc> {
        if bytes.len() != HBM_ROW_BYTES || bytes[7] != 0 {
            return Err(Rc::InvalidParams);
        }
        let cause = match bytes[6] {
            0 => HbmCause::DoubleEcc,
            1 => HbmCause::MultipleSingleEcc,
            _ => return Err(Rc::InvalidParams),
        };
        Ok(Self::new(
            bytes[0],
            bytes[1],
            bytes[2],
            bytes[3],
            read_u16_le(bytes, 4),
            cause,
        ))
    }

    pub fn encode(self) -> [u8; HBM_ROW_BYTES] {
        let [lo, hi] = self.row_addr.to_le_bytes();
        [
            self.hbm_idx,
            self.pc,
            self.sid,
            self.bank_idx,
            lo,
            hi,
            self.cause as u8,
            0,
        ]
    }
}

/// Only the four *output-only* subcommands of send_fw_generic_request.
/// Input-bearing ECC, PID and counter requests have no route through this API.
#[repr(u32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum GenericRead {
    Versions = 0,
    PerformanceState = 4,
    SupportedPerformanceStates = 5,
    PowerLimitConstraints = 6,
}

impl TryFrom<u32> for GenericRead {
    type Error = Rc;
    fn try_from(value: u32) -> Result<Self, Rc> {
        match value {
            0 => Ok(Self::Versions),
            4 => Ok(Self::PerformanceState),
            5 => Ok(Self::SupportedPerformanceStates),
            6 => Ok(Self::PowerLimitConstraints),
            _ => Err(Rc::InvalidPkt),
        }
    }
}

impl GenericRead {
    /// Versions and P-states are opaque board-defined wire responses. Only
    /// the constraints have a public, fixed-size payload in cpucp_if.h.
    pub fn validate(self, data: &[u8]) -> Result<(), Rc> {
        if data.is_empty()
            || data.len() > GENERIC_MAX_BYTES
            || (self == Self::PowerLimitConstraints
                && (data.len() != 8 || read_u32_le(data, 0) > read_u32_le(data, 4)))
        {
            return Err(Rc::Fault);
        }
        Ok(())
    }
}

const _: () = {
    assert!(size_of::<MemoryConsumption>() == MEMORY_BYTES);
    assert!(offset_of!(MemoryConsumption, timestamp_sec) == 24);
    assert!(size_of::<DriverVersions>() == DRIVER_BYTES);
    assert!(offset_of!(DriverVersions, rdma) == 128 && offset_of!(DriverVersions, reserved) == 256);
    assert!(size_of::<HbmRow>() == HBM_ROW_BYTES);
    assert!(offset_of!(HbmRow, row_addr) == 4 && offset_of!(HbmRow, cause) == 6);
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::write_u64_le;

    #[test]
    fn calendar_ranges_and_unused_bits() {
        let time = |y: u64, m: u64, d: u64, h: u64, min: u64, s: u64| {
            y | m << 12 | d << 16 | h << 21 | min << 26 | s << 32
        };
        for (y, m, d) in [(2000, 2, 29), (2024, 2, 29), (4095, 12, 31), (1, 1, 1)] {
            let t = HostTime::decode(time(y, m, d, 23, 59, 59)).unwrap();
            assert_eq!((t.year, t.month, t.day), (y as u16, m as u8, d as u8));
            assert_eq!((t.hour, t.minute, t.second), (23, 59, 59));
        }
        for arg in [
            time(1900, 2, 29, 0, 0, 0),
            time(2100, 2, 29, 0, 0, 0),
            time(2024, 4, 31, 0, 0, 0),
            time(2024, 13, 1, 0, 0, 0),
            time(0, 1, 1, 0, 0, 0),
            time(2024, 0, 1, 0, 0, 0),
            time(2024, 1, 0, 0, 0, 0),
            time(2024, 1, 1, 24, 0, 0),
            time(2024, 1, 1, 0, 60, 0),
            time(2024, 1, 1, 0, 0, 60),
            time(2024, 1, 1, 0, 0, 0) | 1 << 38,
        ] {
            assert_eq!(HostTime::decode(arg), Err(Rc::InvalidParams));
        }
    }

    #[test]
    fn host_records_reject_overflows_and_dirty_string_padding() {
        let mut memory = [0; MEMORY_BYTES];
        for (total, free, used) in [(0, 0, 0), (1, u64::MAX, 2), (234, 199, 36)] {
            write_u64_le(&mut memory, 0, total);
            write_u64_le(&mut memory, 8, free);
            write_u64_le(&mut memory, 16, used);
            assert_eq!(MemoryConsumption::decode(&memory), Err(Rc::InvalidParams));
        }
        let mut versions = [0; DRIVER_BYTES];
        for start in [0, 128, 256] {
            versions[start] = b'A';
        }
        DriverVersions::decode(&versions).unwrap();
        for start in [0, 128, 256] {
            for (offset, b) in [(0, 0), (0, 31), (0, 127), (0, 255), (127, 32)] {
                let mut bad = versions;
                bad[start + offset] = b;
                assert_eq!(DriverVersions::decode(&bad), Err(Rc::InvalidParams));
            }
            let mut bad = versions;
            bad[start..start + 128].fill(b'x');
            assert_eq!(DriverVersions::decode(&bad), Err(Rc::InvalidParams));
        }
    }

    #[test]
    fn wire_rows_and_generic_response_size_are_strict() {
        extern crate std;
        let mut row = [2, 3, 0, 4, 0xfe, 0xca, 0, 0];
        for cause in 0..=1 {
            row[6] = cause;
            let decoded = HbmRow::decode(&row).unwrap();
            assert_eq!(decoded.row_addr, 0xcafe);
            assert_eq!(decoded.encode(), row);
        }
        for bad in [[0, 0, 0, 0, 0, 0, 2, 0], [0, 0, 0, 0, 0, 0, 0, 1]] {
            assert_eq!(HbmRow::decode(&bad), Err(Rc::InvalidParams));
        }
        let limits = GenericRead::PowerLimitConstraints;
        limits.validate(&[42, 0, 0, 0, 0, 1, 0, 0]).unwrap();
        assert_eq!(limits.validate(&[0, 1, 0, 0, 42, 0, 0, 0]), Err(Rc::Fault));
        assert_eq!(limits.validate(&[0; 9]), Err(Rc::Fault));
        let buf = std::vec![0;GENERIC_MAX_BYTES+1];
        for sub in [0, 4, 5] {
            let kind = GenericRead::try_from(sub).unwrap();
            assert_eq!(kind.validate(&[]), Err(Rc::Fault));
            kind.validate(&buf[..GENERIC_MAX_BYTES]).unwrap();
            assert_eq!(kind.validate(&buf), Err(Rc::Fault));
        }
    }
}
