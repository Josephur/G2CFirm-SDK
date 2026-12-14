//! G2CFirm-only, link-time platform handoff. Matches upstream owner.h.
//! It is never a host-submittable packet or a substitute for trusted provisioning.
use super::{CpucpInfo, CpucpNicInfo};
use core::mem::{offset_of, size_of};

pub const MAGIC: u32 = 0x314f_3247;
pub const ABI: u16 = 1;
pub const EXCLUSIVE: u32 = 1;
pub const COHERENT: u32 = 2;
pub const NIC_INFO: u32 = 4;
pub const PLL_INFO: u32 = 8;
pub const IDLE_MASK: u32 = 16;
/// Optional, authenticated host notification sink. This grants no MMIO access.
pub const REPORTS: u32 = 32;
/// Owner-approved UART0 console for local diagnostics.
pub const UART0: u32 = 64;
pub const FAN7_PWM8: u32 = 1;
pub const FAN8_PWM9: u32 = 2;
pub const UNAVAILABLE: u32 = 0;
pub const OK: u32 = 1;
pub const ERROR: u32 = 2;

#[repr(C)]
pub struct A53Owner {
    pub magic: u32,
    pub abi: u16,
    pub bytes: u16,
    pub flags: u32,
    pub poll_us: u32,
    pub pool_dma: u64,
    pub pool_local: u64,
    pub hwmon_layout: u32,
    pub reserved: u32,
    pub info: [u8; size_of::<CpucpInfo>()],
    pub nic_info: [u8; size_of::<CpucpNicInfo>()],
}

impl Default for A53Owner {
    fn default() -> Self {
        // SAFETY: all fields are zero-valid integer or byte array values.
        unsafe { core::mem::zeroed() }
    }
}

impl A53Owner {
    /// Validate the envelope. The receiver must independently check both
    /// addresses, board records and compatibility before its first access.
    pub fn valid_header(&self) -> bool {
        self.magic == MAGIC
            && self.abi == ABI
            && usize::from(self.bytes) == size_of::<Self>()
            && self.reserved == 0
            && self.poll_us != 0
            && self.flags & (EXCLUSIVE | COHERENT) == (EXCLUSIVE | COHERENT)
            && self.flags
                & !(EXCLUSIVE | COHERENT | NIC_INFO | PLL_INFO | IDLE_MASK | REPORTS | UART0)
                == 0
            && matches!(self.hwmon_layout, FAN7_PWM8 | FAN8_PWM9)
            && (self.flags & NIC_INFO != 0 || self.nic_info.iter().all(|b| *b == 0))
    }
}

const _: () = {
    assert!(size_of::<A53Owner>() == 4040);
    assert!(offset_of!(A53Owner, pool_dma) == 16);
    assert!(offset_of!(A53Owner, pool_local) == 24);
    assert!(offset_of!(A53Owner, hwmon_layout) == 32);
    assert!(offset_of!(A53Owner, info) == 40);
    assert!(offset_of!(A53Owner, nic_info) == 1808);
};

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn owner_is_inert_by_default_and_rejects_reserved_fields() {
        let mut record = A53Owner::default();
        assert!(!record.valid_header());
        record.magic = MAGIC;
        record.abi = ABI;
        record.bytes = size_of::<A53Owner>() as u16;
        record.flags = EXCLUSIVE | COHERENT;
        record.hwmon_layout = FAN8_PWM9;
        record.poll_us = 50;
        assert!(record.valid_header());
        for flags in [0, EXCLUSIVE, COHERENT, EXCLUSIVE | COHERENT | 128] {
            record.flags = flags;
            assert!(!record.valid_header());
        }
        record.flags = EXCLUSIVE | COHERENT;
        record.nic_info[2231] = 1;
        assert!(!record.valid_header());
        record.flags |= NIC_INFO;
        assert!(record.valid_header());
        record.reserved = 1;
        assert!(!record.valid_header());
    }
}
