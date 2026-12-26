//! Gaudi 2 NIC and network eDMA engines.
//!
//! [`packet_valid`] checks a single raw, little-endian HCL engine payload,
//! including its queue, exact length and reserved bits. It does not grant
//! permission to access a QP, sync object, memory or register. See
//! `upstream network_abi.h` and `upstream STAGE5_NETWORK_ENGINES.md`.

mod abi;
pub mod command;
mod copy;
pub mod model;
pub use abi::*;
pub use copy::*;
mod packet;
mod session;
pub use session::{Fault, Session};
pub mod sm2;
pub mod topology;
pub mod wqe;
pub mod wtd;
pub mod prog;
pub use packet::{Kind, Packet, packet_supported, packet_valid};

pub const NIC_UP: u32 = 1;
pub const NIC_OUT: u32 = 2;
pub const EDMA_PM: u32 = 3;
pub const EDMA_SM: u32 = 4;
pub const EDMA_SLAVE: u32 = 5;
/// Maximum 256 bytes including the scheduler's four-byte prefix.
pub const MAX_WORDS: usize = 63;
pub const MAX_PORTS: usize = 24;
pub const MAX_UP_PORTS: u32 = 24;
pub const SPLIT_MAX_UP_PORTS: u32 = 21;
pub const MAX_OUT_PORTS: u32 = 3;
/// The embedded SCAL split and the complete scale-up assignment observed
/// on HL-225. No mixed 22/23-port assignment has been established.
pub const fn partition_valid(up: u32, out: u32) -> bool {
    (up | out) >> MAX_PORTS == 0
        && up & out == 0
        && out.count_ones() <= MAX_OUT_PORTS
        && (up.count_ones() <= SPLIT_MAX_UP_PORTS || up == 0x00ff_ffff)
}
pub const CONTEXTS: usize = 16;
pub const COMMUNICATORS: u32 = 11;
pub const EDMA_WORDS: usize = 17;

/// Four aligned 8192-object SM windows at a 2 MiB pitch (LBW low word).
pub const fn is_sob(lbw: u32) -> bool {
    lbw & 0xff9f_8003 == 0xfc10_0000
}

#[cfg(test)]
mod tests;
