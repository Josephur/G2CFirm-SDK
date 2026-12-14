// SPDX-License-Identifier: MIT OR Apache-2.0
//! Static Gaudi 2 ARC identities. Actual enablement, engine rank and NIC
//! partition come from the live configuration. Never infer them from a count.
//!
//! Tier B, gaudi2.c (gaudi2_arc_dccm_bases, gaudi2_user_mapped_blocks_init),
//! gaudi2_blocks_linux_driver.h and gaudi2_arc_{common,host}_packets.h.
use crate::{ProtoError, arc_engine::*, mem_map::CFG_BASE};

/// A hardware ARC ID with a driver DCCM mapping. ID 30 has no physical TPC.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct ArcCore(u8);

impl ArcCore {
    pub const fn new(id: u32) -> Result<Self, ProtoError> {
        if id >= CPU_ID_MAX || id == CPU_ID_TPC_QMAN_ARC24 {
            Err(ProtoError::OutOfRange)
        } else {
            Ok(Self(id as u8))
        }
    }
    pub const fn id(self) -> u32 {
        self.0 as u32
    }
    /// Host-visible physical address of this core's DCCM.
    pub const fn dccm(self) -> u64 {
        let i = self.0 as u64;
        CFG_BASE
            + match self.0 {
                0..=3 => 0x4e9_0000 + i * 0x2_0000,
                4..=5 => 0x42c_0000 + (i - 4) * 0x40_0000,
                6..=29 => 0x400_0000 + ((i - 6) / 6) * 0x20_0000 + ((i - 6) % 6) * 0x1_0000,
                31..=32 => 0x40c_0000 + (i - 31) * 0x40_0000,
                33..=40 => 0x41c_0000 + ((i - 33) / 2) * 0x20_0000 + ((i - 33) % 2) * 0x1_0000,
                41..=42 => 0x4c8_0000 + (i - 41) * 0x1_0000,
                43..=44 => 0x4e0_0000 + (i - 43) * 0x1_0000,
                45..=68 => 0x541_0000 + ((i - 45) / 2) * 0x8_0000 + ((i - 45) % 2) * 0x2_0000,
                _ => unreachable!(),
            }
    }
    /// The two MME-based schedulers expose only one bank to the driver.
    pub const fn mapping_bytes(self) -> u32 {
        if self.0 < 4 {
            SCHED_ARC_DCCM_SIZE
        } else {
            ENGINE_ARC_DCCM_SIZE
        }
    }
    /// Offsets of canary, heartbeat, type, last allocation, assertion, exception.
    pub const fn status_offset(self) -> u32 {
        if self.0 < 6 { 32 * 12 } else { 0 }
    }
    pub const fn scheduler(self) -> Option<SchedulerType> {
        use SchedulerType::*;
        match self.0 {
            0 => Some(Compute),
            1 => Some(ScaleOutRecv),
            2 => Some(ScaleOutSend),
            // The pinned SCAL default lists the GC scheduler before up
            // receive, but binds it to DCORE1_MME_0, physical ARC 4.
            3 => Some(ScaleUpRecv),
            4 => Some(GarbageReduction),
            5 => Some(ScaleUpSend),
            _ => None,
        }
    }
    /// Type in the standard compute and transport layout. NIC assignment
    /// depends on the enabled ports. Require explicit disjoint ownership.
    pub const fn engine(self, up: u32, out: u32) -> Option<EngineType> {
        use EngineType::*;
        match self.0 {
            6..=29 => Some(TpcCompute),
            31..=32 => Some(MmeCompute),
            33..=37 => Some(EdmaCompute),
            38..=40 => Some(EdmaNic),
            41 => Some(PdmaRx),
            42 => Some(PdmaTx),
            43..=44 => Some(RtrMedia),
            45..=68 if up & out == 0 && (up | out) >> 24 == 0 => {
                let port = 1u32 << (self.0 - 45);
                if port & up != 0 {
                    Some(NicScaleUp)
                } else if port & out != 0 {
                    Some(NicScaleOut)
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}
#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    #[test]
    fn linux_mapping_and_disabled_tpc() {
        let cores: std::vec::Vec<_> = (0..CPU_ID_MAX)
            .filter_map(|i| ArcCore::new(i).ok())
            .collect();
        assert_eq!(cores.len(), 68);
        for (i, c) in cores.iter().enumerate() {
            assert_eq!(c.dccm() & 32767, 0);
            assert!(c.status_offset() + 24 <= c.mapping_bytes());
            for b in &cores[..i] {
                assert!(
                    c.dccm() + u64::from(c.mapping_bytes()) <= b.dccm()
                        || b.dccm() + u64::from(b.mapping_bytes()) <= c.dccm()
                );
            }
        }
        for id in [30, 69, 0xfe, 0xff, 0x100, 0x1_0004, u32::MAX] {
            assert!(ArcCore::new(id).is_err());
        }
        for (id, addr) in [
            (0, 0x4e90000),
            (3, 0x4ef0000),
            (4, 0x42c0000),
            (5, 0x46c0000),
            (29, 0x4650000),
            (32, 0x44c0000),
            (38, 0x45d0000),
            (42, 0x4c90000),
            (44, 0x4e10000),
            (68, 0x59b0000),
        ] {
            assert_eq!(ArcCore::new(id).unwrap().dccm(), CFG_BASE + addr);
        }
    }
    #[test]
    fn nic_roles_come_from_the_partition() {
        let c = ArcCore::new(68).unwrap();
        assert_eq!(c.engine(1 << 23, 0), Some(EngineType::NicScaleUp));
        assert_eq!(c.engine(0, 1 << 23), Some(EngineType::NicScaleOut));
        for (a, b) in [
            (0, 0),
            (1, 1 | (1 << 23)),
            (1 << 24, 1 << 23),
            (1 << 23, 1 << 23),
        ] {
            assert_eq!(c.engine(a, b), None);
        }
    }
}
