//! QMAN Engine and Scheduler ARC binary container and command queue ABI.
//!
//! Sources:
//! - Tier B: `HCL/dependencies/qman_fw/engines-arc/include/gaudi2_arc_{common,host,sched}_packets.h`
//! - Tier C: `arc-engines-firmware-1.24.1` (`0x2c` header layout + DCCM Queue 0 flow)

use crate::{ProtoError, read_u32_le, write_u32_le};

/// 16-byte LE container magic inside engine ARC images (`arc-engines-firmware-1.24.1` E1).
pub const ENGINE_ARC_MAGIC_BYTES: [u8; 16] = [
    0x20, 0xBF, 0x35, 0x85, 0xA3, 0x40, 0x56, 0x8E, 0x98, 0xA0, 0xEA, 0xA4, 0xF2, 0x6D, 0x1B, 0x2C,
];

/// 16-byte LE container magic inside scheduler ARC images (`arc-engines-firmware-1.24.1` E1).
pub const SCHED_ARC_MAGIC_BYTES: [u8; 16] = [
    0xF9, 0x7A, 0x6A, 0x32, 0x80, 0x41, 0xB0, 0x68, 0x9C, 0xFA, 0xE6, 0xA7, 0x05, 0x9E, 0x3A, 0xA8,
];

pub const ARC_FW_INIT_CONFIG_VER: u32 = 0x1A;
pub const ENGINE_ARC_CONTAINER_HDR_SIZE: usize = 0x2C; // 44 bytes = 11 u32 dwords
pub const ENGINE_ARC_HBM_IMAGE_SIZE: u32 = 0x4_0000; // 256 KiB
pub const ENGINE_ARC_DCCM_SIZE: u32 = 0x8000; // 32 KiB
pub const SCHED_ARC_DCCM_SIZE: u32 = 0x1_0000; // 64 KiB
pub const DCCM_QUEUE_COUNT: usize = 5;
pub const SCHED_ARC_CCB_STREAM_BUFF_SIZE: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArcImageKind {
    Engine,
    Scheduler,
}

impl ArcImageKind {
    pub const fn magic(self) -> [u8; 16] {
        match self {
            Self::Engine => ENGINE_ARC_MAGIC_BYTES,
            Self::Scheduler => SCHED_ARC_MAGIC_BYTES,
        }
    }
}

/// 44-byte (`0x2C`) header prefix of every `engines_fw/*.bin` file (`arc-engines-firmware-1.24.1` E1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArcContainerHeader {
    pub kind: ArcImageKind,
    pub version: u32,
    pub unknown_dword5: u32,
    pub unknown_dword6: u32,
    pub hbm_size: u32,
    pub hbm_offset: u32,
    pub dccm_size: u32,
    pub dccm_offset: u32,
}

impl ArcContainerHeader {
    pub fn new(kind: ArcImageKind, dccm_size: u32, hbm_size: u32) -> Self {
        Self {
            kind,
            version: ARC_FW_INIT_CONFIG_VER,
            unknown_dword5: 2,
            unknown_dword6: 0,
            hbm_size,
            hbm_offset: ENGINE_ARC_CONTAINER_HDR_SIZE as u32 + dccm_size,
            dccm_size,
            dccm_offset: ENGINE_ARC_CONTAINER_HDR_SIZE as u32,
        }
    }

    pub fn parse(bytes: &[u8]) -> Result<Self, ProtoError> {
        if bytes.len() < ENGINE_ARC_CONTAINER_HDR_SIZE {
            return Err(ProtoError::BufferTooSmall {
                expected: ENGINE_ARC_CONTAINER_HDR_SIZE,
                actual: bytes.len(),
            });
        }
        let mut magic = [0u8; 16];
        magic.copy_from_slice(&bytes[..16]);
        let kind = if magic == ENGINE_ARC_MAGIC_BYTES {
            ArcImageKind::Engine
        } else if magic == SCHED_ARC_MAGIC_BYTES {
            ArcImageKind::Scheduler
        } else {
            return Err(ProtoError::InvalidMagic {
                expected: read_u32_le(&ENGINE_ARC_MAGIC_BYTES, 0),
                actual: read_u32_le(&magic, 0),
            });
        };
        let version = read_u32_le(bytes, 16);
        if version != ARC_FW_INIT_CONFIG_VER {
            return Err(ProtoError::UnsupportedVersion {
                expected: ARC_FW_INIT_CONFIG_VER,
                actual: version,
            });
        }
        let hdr = Self {
            kind,
            version,
            unknown_dword5: read_u32_le(bytes, 20),
            unknown_dword6: read_u32_le(bytes, 24),
            hbm_size: read_u32_le(bytes, 28),
            hbm_offset: read_u32_le(bytes, 32),
            dccm_size: read_u32_le(bytes, 36),
            dccm_offset: read_u32_le(bytes, 40),
        };
        Ok(hdr)
    }

    pub fn validate_sections<'a>(&self, full_blob: &'a [u8]) -> Result<(&'a [u8], &'a [u8]), ProtoError> {
        let dccm_end = (self.dccm_offset as usize)
            .checked_add(self.dccm_size as usize)
            .ok_or(ProtoError::OutOfRange)?;
        let hbm_end = (self.hbm_offset as usize)
            .checked_add(self.hbm_size as usize)
            .ok_or(ProtoError::OutOfRange)?;
        let min_len = dccm_end.max(hbm_end);
        if full_blob.len() < min_len {
            return Err(ProtoError::InvalidSize {
                expected: min_len,
                actual: full_blob.len(),
            });
        }
        let dccm = &full_blob[self.dccm_offset as usize..dccm_end];
        let hbm = &full_blob[self.hbm_offset as usize..hbm_end];
        Ok((dccm, hbm))
    }

    pub fn write_to(&self, dst: &mut [u8; ENGINE_ARC_CONTAINER_HDR_SIZE]) {
        dst[..16].copy_from_slice(&self.kind.magic());
        write_u32_le(dst, 16, self.version);
        write_u32_le(dst, 20, self.unknown_dword5);
        write_u32_le(dst, 24, self.unknown_dword6);
        write_u32_le(dst, 28, self.hbm_size);
        write_u32_le(dst, 32, self.hbm_offset);
        write_u32_le(dst, 36, self.dccm_size);
        write_u32_le(dst, 40, self.dccm_offset);
    }
}

/// Core ID assignments (`gaudi2_arc_common_packets.h` L21..104).
pub const CPU_ID_SCHED_BASE: u32 = 0;
pub const CPU_ID_SCHED_MAX: u32 = 6;
pub const CPU_ID_TPC_QMAN_ARC0: u32 = 6;
pub const CPU_ID_TPC_QMAN_ARC24: u32 = 30; // DCORE0_TPC6 - never present
pub const CPU_ID_MME_QMAN_ARC0: u32 = 31;
pub const CPU_ID_MME_QMAN_ARC1: u32 = 32;
pub const CPU_ID_EDMA_QMAN_ARC0: u32 = 33;
pub const CPU_ID_EDMA_QMAN_ARC7: u32 = 40;
pub const CPU_ID_PDMA_QMAN_ARC0: u32 = 41;
pub const CPU_ID_PDMA_QMAN_ARC1: u32 = 42;
pub const CPU_ID_ROT_QMAN_ARC0: u32 = 43;
pub const CPU_ID_ROT_QMAN_ARC1: u32 = 44;
pub const CPU_ID_NIC_QMAN_ARC0: u32 = 45;
pub const CPU_ID_NIC_QMAN_ARC23: u32 = 68;
pub const CPU_ID_MAX: u32 = 69;
pub const CPU_ID_ALL: u32 = 0xFE;
pub const CPU_ID_INVALID: u32 = 0xFF;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineType {
    MmeCompute = 0,
    TpcCompute = 1,
    EdmaCompute = 2,
    TpcMedia = 3,
    RtrMedia = 4,
    PdmaTx = 5,
    PdmaRx = 6,
    NicScaleUp = 7,
    NicScaleOut = 8,
    EdmaNic = 9,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedulerType {
    Compute = 0,
    GarbageReduction = 1,
    ScaleOutRecv = 2,
    ScaleOutSend = 3,
    ScaleUpRecv = 4,
    ScaleUpSend = 5,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedComputeCmdOpcode {
    FenceWait = 0,
    LbwWrite = 1,
    LbwBurstWrite = 2,
    DispatchBarrier = 3,
    FenceIncImmediate = 4,
    Nop = 5,
    AllocBarrierV2 = 6,
    DispatchComputeEcbListV3 = 7,
    PdmaBatchTransfer = 8,
    UpdateRecipeBaseV2 = 9,
    WaitForExtSignal = 10,
    LbwRead = 11,
    MemFence = 12,
}

impl TryFrom<u32> for SchedComputeCmdOpcode {
    type Error = ProtoError;

    fn try_from(v: u32) -> Result<Self, Self::Error> {
        Ok(match v {
            0 => Self::FenceWait,
            1 => Self::LbwWrite,
            2 => Self::LbwBurstWrite,
            3 => Self::DispatchBarrier,
            4 => Self::FenceIncImmediate,
            5 => Self::Nop,
            6 => Self::AllocBarrierV2,
            7 => Self::DispatchComputeEcbListV3,
            8 => Self::PdmaBatchTransfer,
            9 => Self::UpdateRecipeBaseV2,
            10 => Self::WaitForExtSignal,
            11 => Self::LbwRead,
            12 => Self::MemFence,
            _ => return Err(ProtoError::UnknownVariant(v)),
        })
    }
}

/// Classify a core `ARC_NUM` (`0..68`) to its firmware image role (`gaudi2_arc_common_packets.h`).
pub const fn classify_cpu_id(arc_num: u32) -> Option<(ArcImageKind, u32)> {
    if arc_num < CPU_ID_SCHED_MAX {
        Some((ArcImageKind::Scheduler, arc_num))
    } else if arc_num <= CPU_ID_TPC_QMAN_ARC24 {
        Some((ArcImageKind::Engine, arc_num - CPU_ID_TPC_QMAN_ARC0))
    } else if arc_num <= CPU_ID_MME_QMAN_ARC1 {
        Some((ArcImageKind::Engine, arc_num - CPU_ID_MME_QMAN_ARC0))
    } else if arc_num <= CPU_ID_EDMA_QMAN_ARC7 {
        Some((ArcImageKind::Engine, arc_num - CPU_ID_EDMA_QMAN_ARC0))
    } else if arc_num <= CPU_ID_PDMA_QMAN_ARC1 {
        Some((ArcImageKind::Engine, arc_num - CPU_ID_PDMA_QMAN_ARC0))
    } else if arc_num <= CPU_ID_ROT_QMAN_ARC1 {
        Some((ArcImageKind::Engine, arc_num - CPU_ID_ROT_QMAN_ARC0))
    } else if arc_num <= CPU_ID_NIC_QMAN_ARC23 {
        Some((ArcImageKind::Engine, arc_num - CPU_ID_NIC_QMAN_ARC0))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arc_container_header_roundtrip() {
        let hdr = ArcContainerHeader::new(
            ArcImageKind::Engine,
            ENGINE_ARC_DCCM_SIZE,
            ENGINE_ARC_HBM_IMAGE_SIZE,
        );
        let mut raw = [0u8; ENGINE_ARC_CONTAINER_HDR_SIZE];
        hdr.write_to(&mut raw);
        let parsed = ArcContainerHeader::parse(&raw).unwrap();
        assert_eq!(parsed, hdr);
        assert_eq!(parsed.dccm_offset, 0x2C);
        assert_eq!(parsed.hbm_offset, 0x802C);
    }
}
