//! Dynamic COMMS loader protocol and boot status ABI (`hl_boot_if.h`).
//!
//! Source (Tier B): `drivers.accel.habanalabs.kernel` (`include/linux/habanalabs/hl_boot_if.h`).

use core::mem::{offset_of, size_of};

use crate::crc::ieee_crc32;
use crate::{ProtoError, struct_as_bytes};

pub const VERSION_MAX_LEN: usize = 128;
pub const HL_POWER9_HOST_MAGIC: u32 = 0x1DA3_0009;

pub const HL_COMMS_DESC_MAGIC: u32 = 0x4843_444D; // "HCDM"
pub const HL_COMMS_DESC_VER: u8 = 3;

pub const HL_COMMS_MSG_MAGIC_VALUE: u32 = 0x4843_4D00; // "HCM\0"
pub const HL_COMMS_MSG_MAGIC_MASK: u32 = 0xFFFF_FF00;
pub const HL_COMMS_MSG_MAGIC_VER_MASK: u32 = 0xFF;
pub const HL_COMMS_MSG_MAGIC_V1: u32 = HL_COMMS_MSG_MAGIC_VALUE | 1;
pub const HL_COMMS_MSG_MAGIC_V2: u32 = HL_COMMS_MSG_MAGIC_VALUE | 2;
pub const HL_COMMS_MSG_MAGIC_V3: u32 = HL_COMMS_MSG_MAGIC_VALUE | 3;
pub const HL_COMMS_MSG_MAGIC: u32 = HL_COMMS_MSG_MAGIC_V3;

pub const LKD_FW_ASCII_MSG_MAX_LEN: usize = 128;
pub const LKD_FW_ASCII_MSG_MAX: usize = 4;
pub const LKD_FW_ASCII_MSG_MIN_DESC_VERSION: u8 = 3;

pub const COMMS_COMMAND_SIZE_SHIFT: u32 = 0;
pub const COMMS_COMMAND_SIZE_MASK: u32 = 0x01FF_FFFF;
pub const COMMS_COMMAND_CMD_SHIFT: u32 = 27;
pub const COMMS_COMMAND_CMD_MASK: u32 = 0xF800_0000;

pub const COMMS_STATUS_OFFSET_SHIFT: u32 = 0;
pub const COMMS_STATUS_OFFSET_MASK: u32 = 0x03FF_FFFF;
pub const COMMS_STATUS_OFFSET_ALIGN_SHIFT: u32 = 2;
pub const COMMS_STATUS_RAM_TYPE_SHIFT: u32 = 26;
pub const COMMS_STATUS_RAM_TYPE_MASK: u32 = 0x0C00_0000;
pub const COMMS_STATUS_STATUS_SHIFT: u32 = 28;
pub const COMMS_STATUS_STATUS_MASK: u32 = 0xF000_0000;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuBootErr {
    DramInitFail = 0,
    FitCorrupted = 1,
    TsInitFail = 2,
    DramSkipped = 3,
    BmcWaitSkipped = 4,
    NicDataNotRdy = 5,
    NicFwFail = 6,
    SecurityNotRdy = 7,
    SecurityFail = 8,
    EfuseFail = 9,
    PriImgVerFail = 10,
    SecImgVerFail = 11,
    PllFail = 12,
    DeviceUnusableFail = 13,
    Arc0HaltAckNotRcvd = 14,
    Arc1HaltAckNotRcvd = 15,
    Arc0RunAckNotRcvd = 16,
    Arc1RunAckNotRcvd = 17,
    BootFwCritErr = 18,
    BinningFail = 19,
    TpmFail = 20,
    TmpThreshInitFail = 21,
    EepromFail = 22,
    EngArcMemScrubFail = 23,
    Enabled = 31,
    ScndEn = 63,
}

impl CpuBootErr {
    #[inline]
    pub const fn bit0(self) -> u32 {
        let idx = self as u32;
        if idx < 32 { 1u32 << idx } else { 0 }
    }

    #[inline]
    pub const fn bit1(self) -> u32 {
        let idx = self as u32;
        if idx >= 32 && idx < 64 {
            1u32 << (idx - 32)
        } else {
            0
        }
    }
}

pub const CPU_BOOT_ERR_FATAL_MASK: u32 = CpuBootErr::DramInitFail.bit0()
    | CpuBootErr::PllFail.bit0()
    | CpuBootErr::BinningFail.bit0()
    | CpuBootErr::DramSkipped.bit0()
    | CpuBootErr::EngArcMemScrubFail.bit0()
    | CpuBootErr::EepromFail.bit0();

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuBootDevSts {
    SecurityEn = 0,
    DebugEn = 1,
    WatchdogEn = 2,
    DramInitEn = 3,
    BmcWaitEn = 4,
    E2eCredEn = 5,
    HbmCredEn = 6,
    RlEn = 7,
    SramScrEn = 8,
    DramScrEn = 9,
    FwHardRstEn = 10,
    PllInfoEn = 11,
    SpSramEn = 12,
    ClkGateEn = 13,
    HbmEccEn = 14,
    PktPiAckEn = 15,
    FwLdComEn = 16,
    FwIatuConfEn = 17,
    FwNicMacEn = 18,
    DynPllEn = 19,
    GicPrivilegedEn = 20,
    EqIndexEn = 21,
    MultiIrqPollEn = 22,
    FwNicStatXpcs91En = 23,
    FwNicStatExtEn = 24,
    IsIdleCheckEn = 25,
    MapHwmonEn = 26,
    NicMemClearEn = 27,
    MmuPgtblDramEn = 28,
    BmuRemapDeprecated = 29,
    BmuRemapEn = 30,
    Enabled = 31,
    ScndEn = 63,
}

impl CpuBootDevSts {
    #[inline]
    pub const fn bit0(self) -> u32 {
        let idx = self as u32;
        if idx < 32 { 1u32 << idx } else { 0 }
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuBootStatus {
    Na = 0,
    InWfe = 1,
    DramRdy = 2,
    SramAvail = 3,
    InBtl = 4,
    InPreboot = 5,
    InSpl = 6,
    InUboot = 7,
    DramInitFail = 8,
    FitCorrupted = 9,
    UbootNotReady = 10,
    NicFwRdy = 11,
    TsInitFail = 12,
    DramSkipped = 13,
    BmcWaitingSkipped = 14,
    ReadyToBoot = 15,
    WaitingForBootFit = 16,
    SecurityReady = 17,
    FwShutdownPrep = 18,
}

impl TryFrom<u32> for CpuBootStatus {
    type Error = ProtoError;

    fn try_from(v: u32) -> Result<Self, Self::Error> {
        Ok(match v {
            0 => Self::Na,
            1 => Self::InWfe,
            2 => Self::DramRdy,
            3 => Self::SramAvail,
            4 => Self::InBtl,
            5 => Self::InPreboot,
            6 => Self::InSpl,
            7 => Self::InUboot,
            8 => Self::DramInitFail,
            9 => Self::FitCorrupted,
            10 => Self::UbootNotReady,
            11 => Self::NicFwRdy,
            12 => Self::TsInitFail,
            13 => Self::DramSkipped,
            14 => Self::BmcWaitingSkipped,
            15 => Self::ReadyToBoot,
            16 => Self::WaitingForBootFit,
            17 => Self::SecurityReady,
            18 => Self::FwShutdownPrep,
            _ => return Err(ProtoError::UnknownVariant(v)),
        })
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommsCmd {
    Noop = 0,
    ClrSts = 1,
    RstState = 2,
    PrepDesc = 3,
    DataRdy = 4,
    Exec = 5,
    RstDev = 6,
    GotoWfe = 7,
    SkipBmc = 8,
    LowPllOpp = 9,
    PrepDescElbi = 10,
}

impl TryFrom<u32> for CommsCmd {
    type Error = ProtoError;

    fn try_from(v: u32) -> Result<Self, Self::Error> {
        Ok(match v {
            0 => Self::Noop,
            1 => Self::ClrSts,
            2 => Self::RstState,
            3 => Self::PrepDesc,
            4 => Self::DataRdy,
            5 => Self::Exec,
            6 => Self::RstDev,
            7 => Self::GotoWfe,
            8 => Self::SkipBmc,
            9 => Self::LowPllOpp,
            10 => Self::PrepDescElbi,
            _ => return Err(ProtoError::UnknownVariant(v)),
        })
    }
}

/// Decoded LKD -> FW `mmKMD_MSG_TO_CPU` register word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommsCommand {
    pub cmd: CommsCmd,
    pub size: u32,
}

impl CommsCommand {
    #[inline]
    pub const fn new(cmd: CommsCmd, size: u32) -> Result<Self, ProtoError> {
        if size > COMMS_COMMAND_SIZE_MASK {
            Err(ProtoError::OutOfRange)
        } else {
            Ok(Self { cmd, size })
        }
    }

    #[inline]
    pub const fn encode(self) -> u32 {
        (((self.cmd as u32) << COMMS_COMMAND_CMD_SHIFT) & COMMS_COMMAND_CMD_MASK)
            | (self.size & COMMS_COMMAND_SIZE_MASK)
    }

    #[inline]
    pub fn decode(raw: u32) -> Result<Self, ProtoError> {
        let cmd_raw = (raw & COMMS_COMMAND_CMD_MASK) >> COMMS_COMMAND_CMD_SHIFT;
        let cmd = CommsCmd::try_from(cmd_raw)?;
        let size = (raw & COMMS_COMMAND_SIZE_MASK) >> COMMS_COMMAND_SIZE_SHIFT;
        Ok(Self { cmd, size })
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommsSts {
    Noop = 0,
    Ack = 1,
    Ok = 2,
    Err = 3,
    ValidErr = 4,
    TimeoutErr = 5,
}

impl TryFrom<u32> for CommsSts {
    type Error = ProtoError;

    fn try_from(v: u32) -> Result<Self, Self::Error> {
        Ok(match v {
            0 => Self::Noop,
            1 => Self::Ack,
            2 => Self::Ok,
            3 => Self::Err,
            4 => Self::ValidErr,
            5 => Self::TimeoutErr,
            _ => return Err(ProtoError::UnknownVariant(v)),
        })
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommsRamType {
    Sram = 0,
    Dram = 1,
}

impl TryFrom<u32> for CommsRamType {
    type Error = ProtoError;

    fn try_from(v: u32) -> Result<Self, Self::Error> {
        Ok(match v {
            0 => Self::Sram,
            1 => Self::Dram,
            _ => return Err(ProtoError::UnknownVariant(v)),
        })
    }
}

/// Decoded FW -> LKD `mmCPU_CMD_STATUS_TO_HOST` register word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommsStatus {
    pub status: CommsSts,
    pub ram_type: CommsRamType,
    /// Word-aligned (`>> 2`) offset inside the selected RAM base.
    pub offset_aligned_words: u32,
}

impl CommsStatus {
    pub const fn from_byte_offset(
        status: CommsSts,
        ram_type: CommsRamType,
        byte_offset: u32,
    ) -> Result<Self, ProtoError> {
        if (byte_offset & 0x3) != 0 {
            return Err(ProtoError::InvalidAlignment);
        }
        let words = byte_offset >> COMMS_STATUS_OFFSET_ALIGN_SHIFT;
        if words > COMMS_STATUS_OFFSET_MASK {
            return Err(ProtoError::OutOfRange);
        }
        Ok(Self {
            status,
            ram_type,
            offset_aligned_words: words,
        })
    }

    #[inline]
    pub const fn byte_offset(self) -> u32 {
        (self.offset_aligned_words & COMMS_STATUS_OFFSET_MASK) << COMMS_STATUS_OFFSET_ALIGN_SHIFT
    }

    #[inline]
    pub const fn encode(self) -> u32 {
        (((self.status as u32) << COMMS_STATUS_STATUS_SHIFT) & COMMS_STATUS_STATUS_MASK)
            | (((self.ram_type as u32) << COMMS_STATUS_RAM_TYPE_SHIFT) & COMMS_STATUS_RAM_TYPE_MASK)
            | ((self.offset_aligned_words << COMMS_STATUS_OFFSET_SHIFT) & COMMS_STATUS_OFFSET_MASK)
    }

    pub fn decode(raw: u32) -> Result<Self, ProtoError> {
        let sts = CommsSts::try_from((raw & COMMS_STATUS_STATUS_MASK) >> COMMS_STATUS_STATUS_SHIFT)?;
        let ram =
            CommsRamType::try_from((raw & COMMS_STATUS_RAM_TYPE_MASK) >> COMMS_STATUS_RAM_TYPE_SHIFT)?;
        let words = (raw & COMMS_STATUS_OFFSET_MASK) >> COMMS_STATUS_OFFSET_SHIFT;
        Ok(Self {
            status: sts,
            ram_type: ram,
            offset_aligned_words: words,
        })
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommsMsgType {
    Desc = 0,
    ResetCause = 1,
    FwCfgSkip = 2,
    BinningConf = 3,
    EepromDefaults = 4,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsciiMsgLevel {
    Err = 0,
    Wrn = 1,
    Inf = 2,
    Dbg = 3,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommsResetCause {
    Unknown = 0,
    Heartbeat = 1,
    Tdr = 2,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpuDynRegs {
    pub cpu_pq_base_addr_low: u32,
    pub cpu_pq_base_addr_high: u32,
    pub cpu_pq_length: u32,
    pub cpu_pq_init_status: u32,
    pub cpu_eq_base_addr_low: u32,
    pub cpu_eq_base_addr_high: u32,
    pub cpu_eq_length: u32,
    pub cpu_eq_ci: u32,
    pub cpu_cq_base_addr_low: u32,
    pub cpu_cq_base_addr_high: u32,
    pub cpu_cq_length: u32,
    pub cpu_pf_pq_pi: u32,
    pub cpu_boot_dev_sts0: u32,
    pub cpu_boot_dev_sts1: u32,
    pub cpu_boot_err0: u32,
    pub cpu_boot_err1: u32,
    pub cpu_boot_status: u32,
    pub fw_upd_sts: u32,
    pub fw_upd_cmd: u32,
    pub fw_upd_pending_sts: u32,
    pub fuse_ver_offset: u32,
    pub preboot_ver_offset: u32,
    pub uboot_ver_offset: u32,
    pub hw_state: u32,
    pub kmd_msg_to_cpu: u32,
    pub cpu_cmd_status_to_host: u32,
    pub gic_host_pi_upd_irq: u32,
    pub gic_tpc_qm_irq_ctrl: u32,
    pub gic_mme_qm_irq_ctrl: u32,
    pub gic_dma_qm_irq_ctrl: u32,
    pub gic_nic_qm_irq_ctrl: u32,
    pub gic_dma_core_irq_ctrl: u32,
    pub gic_host_halt_irq: u32,
    pub gic_host_ints_irq: u32,
    pub reserved0: u32,
    pub gic_rot_qm_irq_ctrl: u32,
    pub reserved1: u32,
    pub eng_arc_irq_ctrl: u32,
    pub reserved2: [u32; 20],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LkdFwBinningInfo {
    pub tpc_mask_l: u64,
    pub dec_mask: u32,
    pub dram_mask: u32,
    pub edma_mask: u32,
    pub mme_mask_l: u32,
    pub mme_mask_h: u32,
    pub rot_mask: u32,
    pub xbar_mask: u32,
    pub reserved0: u32,
    pub tpc_mask_h: u64,
    pub nic_mask: u64,
    pub reserved1: [u32; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommsDescHeader {
    pub magic: u32,
    pub crc32: u32,
    pub size: u16,
    pub version: u8,
    pub reserved: [u8; 5],
}

impl Default for CommsDescHeader {
    fn default() -> Self {
        Self {
            magic: HL_COMMS_DESC_MAGIC,
            crc32: 0,
            size: 0,
            version: HL_COMMS_DESC_VER,
            reserved: [0; 5],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommsMsgHeader {
    pub magic: u32,
    pub crc32: u32,
    pub size: u16,
    pub version: u8,
    pub msg_type: u8,
    pub reserved: [u8; 4],
}

impl Default for CommsMsgHeader {
    fn default() -> Self {
        Self {
            magic: HL_COMMS_MSG_MAGIC,
            crc32: 0,
            size: 0,
            version: HL_COMMS_DESC_VER,
            msg_type: CommsMsgType::Desc as u8,
            reserved: [0; 4],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LkdFwAsciiMsg {
    pub valid: u8,
    pub msg_lvl: u8,
    pub reserved: [u8; 6],
    pub msg: [u8; LKD_FW_ASCII_MSG_MAX_LEN],
}

impl Default for LkdFwAsciiMsg {
    fn default() -> Self {
        Self {
            valid: 0,
            msg_lvl: AsciiMsgLevel::Inf as u8,
            reserved: [0; 6],
            msg: [0; LKD_FW_ASCII_MSG_MAX_LEN],
        }
    }
}

impl LkdFwAsciiMsg {
    pub fn from_str_trunc(level: AsciiMsgLevel, text: &str) -> Self {
        let mut out = Self {
            valid: 1,
            msg_lvl: level as u8,
            reserved: [0; 6],
            msg: [0; LKD_FW_ASCII_MSG_MAX_LEN],
        };
        let bytes = text.as_bytes();
        let copy_len = bytes.len().min(LKD_FW_ASCII_MSG_MAX_LEN - 1);
        out.msg[..copy_len].copy_from_slice(&bytes[..copy_len]);
        out
    }
}

/// Primary COMMS descriptor payload (mirrors `struct lkd_fw_comms_desc` in `hl_boot_if.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LkdFwCommsDesc {
    pub header: CommsDescHeader,
    pub cpu_dyn_regs: CpuDynRegs,
    pub fuse_ver: [u8; VERSION_MAX_LEN],
    pub cur_fw_ver: [u8; VERSION_MAX_LEN],
    pub reserved0: [u8; VERSION_MAX_LEN],
    pub img_addr: u64,
    pub binning_info: LkdFwBinningInfo,
    pub ascii_msg: [LkdFwAsciiMsg; LKD_FW_ASCII_MSG_MAX],
    pub rsvd_mem_size_mb: u32,
    pub reserved1: [u8; 4],
}

impl Default for LkdFwCommsDesc {
    fn default() -> Self {
        Self {
            header: CommsDescHeader::default(),
            cpu_dyn_regs: CpuDynRegs::default(),
            fuse_ver: [0; VERSION_MAX_LEN],
            cur_fw_ver: [0; VERSION_MAX_LEN],
            reserved0: [0; VERSION_MAX_LEN],
            img_addr: 0,
            binning_info: LkdFwBinningInfo::default(),
            ascii_msg: [LkdFwAsciiMsg::default(); LKD_FW_ASCII_MSG_MAX],
            rsvd_mem_size_mb: 0,
            reserved1: [0; 4],
        }
    }
}

impl LkdFwCommsDesc {
    pub const HEADER_SIZE: usize = size_of::<CommsDescHeader>();
    pub const PAYLOAD_SIZE: usize = size_of::<Self>() - Self::HEADER_SIZE;

    /// Populate header (`magic`, `version`, `size`, and IEEE `crc32` over body bytes).
    pub fn seal(&mut self) {
        self.header.magic = HL_COMMS_DESC_MAGIC;
        self.header.version = HL_COMMS_DESC_VER;
        self.header.size = Self::PAYLOAD_SIZE as u16;
        self.header.reserved = [0; 5];
        // SAFETY: LkdFwCommsDesc is #[repr(C)] over integer/byte fields with zero padding gaps.
        let bytes = unsafe { struct_as_bytes(self) };
        self.header.crc32 = ieee_crc32(&bytes[Self::HEADER_SIZE..]);
    }

    /// Verify magic, minimum version, payload size, and IEEE CRC-32.
    pub fn verify(&self) -> Result<(), ProtoError> {
        if self.header.magic != HL_COMMS_DESC_MAGIC {
            return Err(ProtoError::InvalidMagic {
                expected: HL_COMMS_DESC_MAGIC,
                actual: self.header.magic,
            });
        }
        if self.header.version < LKD_FW_ASCII_MSG_MIN_DESC_VERSION {
            return Err(ProtoError::UnsupportedVersion {
                expected: LKD_FW_ASCII_MSG_MIN_DESC_VERSION as u32,
                actual: self.header.version as u32,
            });
        }
        if (self.header.size as usize) != Self::PAYLOAD_SIZE {
            return Err(ProtoError::InvalidSize {
                expected: Self::PAYLOAD_SIZE,
                actual: self.header.size as usize,
            });
        }
        let bytes = unsafe { struct_as_bytes(self) };
        let actual = ieee_crc32(&bytes[Self::HEADER_SIZE..]);
        if actual != self.header.crc32 {
            return Err(ProtoError::CrcMismatch {
                expected: self.header.crc32,
                actual,
            });
        }
        Ok(())
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { struct_as_bytes(self) }
    }
}

/// Body struct for `HL_COMMS_DESC_TYPE` inside `LkdFwCommsMsg` (`hl_boot_if.h` L653-666).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LkdFwCommsDescPayload {
    pub cpu_dyn_regs: CpuDynRegs,
    pub fuse_ver: [u8; VERSION_MAX_LEN],
    pub cur_fw_ver: [u8; VERSION_MAX_LEN],
    pub reserved0: [u8; VERSION_MAX_LEN],
    pub img_addr: u64,
    pub binning_info: LkdFwBinningInfo,
    pub ascii_msg: [LkdFwAsciiMsg; LKD_FW_ASCII_MSG_MAX],
    pub rsvd_mem_size_mb: u32,
    pub reserved1: [u8; 4],
}

impl Default for LkdFwCommsDescPayload {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

/// Union payload of `struct lkd_fw_comms_msg` (`hl_boot_if.h` L652-677).
#[repr(C)]
#[derive(Clone, Copy)]
pub union LkdFwCommsMsgPayload {
    pub desc: LkdFwCommsDescPayload,
    pub reset_cause: u8,
    pub fw_cfg_skip: u8,
    pub eeprom_defaults_on_err: u8,
    pub binning_conf: LkdFwBinningInfo,
}

/// Tagged dynamic COMMS message container (`struct lkd_fw_comms_msg`, `hl_boot_if.h` L649-678).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LkdFwCommsMsg {
    pub header: CommsMsgHeader,
    pub payload: LkdFwCommsMsgPayload,
}

impl LkdFwCommsMsg {
    pub fn reset_cause(cause: CommsResetCause) -> Self {
        let mut msg = Self {
            header: CommsMsgHeader {
                magic: HL_COMMS_MSG_MAGIC,
                crc32: 0,
                size: 1,
                version: HL_COMMS_DESC_VER,
                msg_type: CommsMsgType::ResetCause as u8,
                reserved: [0; 4],
            },
            payload: LkdFwCommsMsgPayload {
                desc: LkdFwCommsDescPayload::default(),
            },
        };
        msg.payload.reset_cause = cause as u8;
        let bytes = unsafe { struct_as_bytes(&msg) };
        let hdr_sz = size_of::<CommsMsgHeader>();
        msg.header.crc32 = ieee_crc32(&bytes[hdr_sz..hdr_sz + 1]);
        msg
    }

    pub fn verify(&self) -> Result<(), ProtoError> {
        if (self.header.magic & HL_COMMS_MSG_MAGIC_MASK) != HL_COMMS_MSG_MAGIC_VALUE {
            return Err(ProtoError::InvalidMagic {
                expected: HL_COMMS_MSG_MAGIC,
                actual: self.header.magic,
            });
        }
        let hdr_sz = size_of::<CommsMsgHeader>();
        let payload_len = self.header.size as usize;
        if payload_len > size_of::<LkdFwCommsMsgPayload>() {
            return Err(ProtoError::InvalidSize {
                expected: size_of::<LkdFwCommsMsgPayload>(),
                actual: payload_len,
            });
        }
        let bytes = unsafe { struct_as_bytes(self) };
        let actual = ieee_crc32(&bytes[hdr_sz..hdr_sz + payload_len]);
        if actual != self.header.crc32 {
            return Err(ProtoError::CrcMismatch {
                expected: self.header.crc32,
                actual,
            });
        }
        Ok(())
    }
}

/// Write a NUL-padded ASCII version string into a fixed buffer.
pub fn write_c_str<const N: usize>(dst: &mut [u8; N], text: &str) {
    dst.fill(0);
    let bytes = text.as_bytes();
    let len = bytes.len().min(N.saturating_sub(1));
    dst[..len].copy_from_slice(&bytes[..len]);
}

/// Decode a NUL-terminated UTF-8 string slice from a fixed byte buffer.
pub fn read_c_str(buf: &[u8]) -> &str {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    core::str::from_utf8(&buf[..end]).unwrap_or("<non-utf8>")
}

// Compile-time ABI size and offset checks against hl_boot_if.h
const _: () = {
    assert!(size_of::<CpuDynRegs>() == 58 * 4);
    assert!(size_of::<LkdFwBinningInfo>() == 88);
    assert!(size_of::<CommsDescHeader>() == 16);
    assert!(size_of::<CommsMsgHeader>() == 16);
    assert!(size_of::<LkdFwAsciiMsg>() == 136);
    assert!(size_of::<LkdFwCommsDesc>() == 1280);
    assert!(size_of::<LkdFwCommsDescPayload>() == 1264);
    assert!(size_of::<LkdFwCommsMsg>() == 1280);
    assert!(offset_of!(LkdFwCommsDesc, cpu_dyn_regs) == 16);
    assert!(offset_of!(LkdFwCommsDesc, img_addr) == 632);
    assert!(offset_of!(LkdFwCommsDesc, binning_info) == 640);
    assert!(offset_of!(LkdFwCommsDesc, ascii_msg) == 728);
    assert!(offset_of!(LkdFwCommsDesc, rsvd_mem_size_mb) == 1272);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_and_status_bitpacking() {
        let cmd = CommsCommand::new(CommsCmd::PrepDesc, 0x12_3456).unwrap();
        let dec = CommsCommand::decode(cmd.encode()).unwrap();
        assert_eq!(dec, cmd);

        let sts = CommsStatus::from_byte_offset(CommsSts::Ok, CommsRamType::Sram, 0x80_0000).unwrap();
        assert_eq!(sts.byte_offset(), 0x80_0000);
        let dec_s = CommsStatus::decode(sts.encode()).unwrap();
        assert_eq!(dec_s, sts);
    }

    #[test]
    fn comms_desc_seal_and_verify() {
        let mut desc = LkdFwCommsDesc::default();
        write_c_str(&mut desc.cur_fw_ver, "g2cf-0.1.0");
        desc.img_addr = crate::mem_map::SRAM_BASE_ADDR + crate::mem_map::UBOOT_FW_OFFSET;
        desc.rsvd_mem_size_mb = crate::mem_map::DRAM_RSVD_FW_SIZE_MB;
        desc.ascii_msg[0] = LkdFwAsciiMsg::from_str_trunc(AsciiMsgLevel::Inf, "G2CFirm ready");
        desc.seal();
        assert!(desc.verify().is_ok());

        desc.img_addr ^= 1;
        assert!(matches!(desc.verify(), Err(ProtoError::CrcMismatch { .. })));

        let msg = LkdFwCommsMsg::reset_cause(CommsResetCause::Heartbeat);
        assert!(msg.verify().is_ok());
    }
}
