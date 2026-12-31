#![no_std]
//! Clean-room `#![no_std]` hardware/firmware ABI definitions for Intel/Habana Gaudi2.
//!
//! All addresses, register offsets, structure layouts, and constants here trace directly
//! to verified Gaudi Grimoire corpus sources (`hl_boot_if.h`, `cpucp_if.h`, `gaudi2.h`,
//! `gaudi2_fw_if.h`, `gaudi2_reg_map.h`, `hl_boot_desc.h`, `hl_fit_if.h`, `hl_sec_if.h`,
//! `gaudi2_arc_*_packets.h`).

pub mod arc_engine;
pub mod boot_desc;
pub mod collective;
pub mod comms;
pub mod cpucp;
pub mod crc;
pub mod crypto;
pub mod dec;
pub mod edma;
pub mod fdt;
pub mod mem_map;
pub mod mme_indirect;
pub mod network;
pub mod pdma;
pub mod qman;
pub mod regs;
pub mod rot;
pub mod sched;
pub mod sched_loop;
pub mod topology;
pub mod tpc_indirect;
pub mod window;

/// Protocol parsing, encoding, and validation errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProtoError {
    BufferTooSmall { expected: usize, actual: usize },
    InvalidMagic { expected: u32, actual: u32 },
    UnsupportedVersion { expected: u32, actual: u32 },
    InvalidSize { expected: usize, actual: usize },
    CrcMismatch { expected: u32, actual: u32 },
    UnknownVariant(u32),
    InvalidAlignment,
    OutOfRange,
}

impl core::fmt::Display for ProtoError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BufferTooSmall { expected, actual } => {
                write!(
                    f,
                    "buffer too small: expected >= {expected} B, got {actual} B"
                )
            }
            Self::InvalidMagic { expected, actual } => {
                write!(
                    f,
                    "invalid magic: expected {expected:#010x}, got {actual:#010x}"
                )
            }
            Self::UnsupportedVersion { expected, actual } => {
                write!(f, "unsupported version: expected {expected}, got {actual}")
            }
            Self::InvalidSize { expected, actual } => {
                write!(f, "invalid size: expected {expected} B, got {actual} B")
            }
            Self::CrcMismatch { expected, actual } => {
                write!(
                    f,
                    "CRC-32 mismatch: expected {expected:#010x}, got {actual:#010x}"
                )
            }
            Self::UnknownVariant(v) => write!(f, "unknown enum variant: {v} ({v:#x})"),
            Self::InvalidAlignment => write!(f, "invalid alignment"),
            Self::OutOfRange => write!(f, "address or value out of range"),
        }
    }
}

#[inline]
pub fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
pub fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
pub fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline]
pub fn write_u16_le(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn write_u32_le(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn write_u64_le(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

/// View a POD `Copy` struct as raw immutable bytes.
///
/// # Safety
/// Caller must ensure `T` contains no uninitialized padding bytes or interior mutability.
#[inline]
pub unsafe fn struct_as_bytes<T: Copy>(val: &T) -> &[u8] {
    unsafe {
        core::slice::from_raw_parts((val as *const T).cast::<u8>(), core::mem::size_of::<T>())
    }
}
