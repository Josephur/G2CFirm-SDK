//! CPU-CP Primary Queue (PQ), Completion Queue (CQ), Event Queue (EQ), and packet ABI (`cpucp_if.h`).
//!
//! Source (Tier B): `drivers.accel.habanalabs.kernel` (`include/linux/habanalabs/cpucp_if.h`).

use core::mem::{offset_of, size_of};

use crate::{ProtoError, struct_as_bytes};

pub mod handoff;
pub mod management;

/// Tier B, common/habanalabs.h, HL_QUEUE_LENGTH and HL_EQ_LENGTH (entries).
pub const HL_QUEUE_LENGTH: usize = 4096;
pub const HL_EQ_LENGTH: usize = 64;
/// Gaudi2's driver-programmed shared DMA pool size, common/habanalabs.h.
pub const HL_CPU_ACCESSIBLE_MEM_SIZE: u32 = 2 * 1024 * 1024;
pub const CPUCP_PACKET_FENCE_VAL: u32 = 0xFE8C_E7A5;
/// Tier B, common/firmware_if.c, hl_fw_send_cpu_message. A wrapped PI can be zero.
pub const CPUCP_PACKET_PENDING: u32 = u32::MAX;

pub const CPUCP_PKT_CTL_RC_SHIFT: u32 = 12;
pub const CPUCP_PKT_CTL_RC_MASK: u32 = 0x0000_F000;
pub const CPUCP_PKT_CTL_OPCODE_SHIFT: u32 = 16;
pub const CPUCP_PKT_CTL_OPCODE_MASK: u32 = 0x1FFF_0000;

pub const EQ_CTL_READY_MASK: u32 = 0x8000_0000;
pub const EQ_CTL_EVENT_MODE_SHIFT: u32 = 28;
pub const EQ_CTL_EVENT_MODE_MASK: u32 = 0x7000_0000;
pub const EQ_CTL_EVENT_TYPE_SHIFT: u32 = 16;
pub const EQ_CTL_EVENT_TYPE_MASK: u32 = 0x0FFF_0000;
pub const EQ_CTL_INDEX_MASK: u32 = 0x0000_FFFF;

pub const EQ_FLAGS_CRITICAL_EVENT_MASK: u16 = 0x0001;

pub const PLL_MAP_MAX_BITS: usize = 128;
pub const PLL_MAP_LEN: usize = PLL_MAP_MAX_BITS / 8; // 16
pub const CARD_NAME_MAX_LEN: usize = 16;
pub const CPUCP_MAX_SENSORS: usize = 128;
pub const CPUCP_MAX_NICS: usize = 128;
pub const CPUCP_LANES_PER_NIC: usize = 4;
pub const CPUCP_NIC_QSFP_EEPROM_MAX_LEN: usize = 1024;
pub const CPUCP_MAX_NIC_LANES: usize = CPUCP_MAX_NICS * CPUCP_LANES_PER_NIC;
pub const CPUCP_NIC_MASK_ARR_LEN: usize = CPUCP_MAX_NICS.div_ceil(64); // 2
pub const CPUCP_NIC_POLARITY_ARR_LEN: usize = CPUCP_MAX_NIC_LANES.div_ceil(64); // 8
pub const CPUCP_HBM_ROW_REPLACE_MAX: usize = 32;
pub const PAGE_DISCARD_MAX: usize = 64;
pub const ETH_ALEN: usize = 6;

pub const CPUCP_SEC_CONF_ENABLED_MASK: u8 = 0x01;
pub const CPUCP_SEC_CONF_FLASH_WP_MASK: u8 = 0x02;
pub const CPUCP_SEC_CONF_EEPROM_WP_MASK: u8 = 0x04;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PqInitStatus {
    Na = 0,
    ReadyForCp = 1,
    ReadyForHost = 2,
    ReadyForCpSingleMsi = 3,
    LenNotPowerOfTwoErr = 4,
    IllegalQAddrErr = 5,
}

impl TryFrom<u32> for PqInitStatus {
    type Error = ProtoError;

    fn try_from(v: u32) -> Result<Self, Self::Error> {
        Ok(match v {
            0 => Self::Na,
            1 => Self::ReadyForCp,
            2 => Self::ReadyForHost,
            3 => Self::ReadyForCpSingleMsi,
            4 => Self::LenNotPowerOfTwoErr,
            5 => Self::IllegalQAddrErr,
            _ => return Err(ProtoError::UnknownVariant(v)),
        })
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpucpPacketId {
    DisablePciAccess = 1,
    EnablePciAccess = 2,
    TemperatureGet = 3,
    VoltageGet = 4,
    CurrentGet = 5,
    FanSpeedGet = 6,
    PwmGet = 7,
    PwmSet = 8,
    FrequencySet = 9,
    FrequencyGet = 10,
    LedSet = 11,
    I2cWr = 12,
    I2cRd = 13,
    InfoGet = 14,
    FlashProgramRemoved = 15,
    UnmaskRazwiIrq = 16,
    UnmaskRazwiIrqArray = 17,
    Test = 18,
    FrequencyCurrGet = 19,
    MaxPowerGet = 20,
    MaxPowerSet = 21,
    EepromDataGet = 22,
    NicInfoGet = 23,
    TemperatureSet = 24,
    VoltageSet = 25,
    CurrentSet = 26,
    PcieThroughputGet = 27,
    PcieReplayCntGet = 28,
    TotalEnergyGet = 29,
    PllInfoGet = 30,
    NicStatus = 31,
    PowerGet = 32,
    NicPfcSet = 33,
    NicFaultGet = 34,
    NicLpbkSet = 35,
    NicMacCfg = 36,
    MsiInfoSet = 37,
    NicXpcs91RegsGet = 38,
    NicStatRegsGet = 39,
    NicStatRegsClr = 40,
    NicStatRegsAllGet = 41,
    IsIdleCheck = 42,
    HbmReplacedRowsInfoGet = 43,
    HbmPendingRowsStatus = 44,
    PowerSet = 45,
    SecuritySet = 46,
    EngineCoreAsidSet = 47,
    MmuPagesGet = 48,
    SecAttestGet = 49,
    InfoSignedGet = 50,
    NicSetCheckers = 51,
    MonitorDumpGet = 52,
    BinningDone = 53,
    NicWqeAsidSet = 54,
    NicEccIntrsUnmask = 55,
    GenericPassthrough = 56,
    BinningSet = 57,
    ActiveStatusSet = 58,
    NicMacTxReset = 59,
    WdDisable = 60,
    NicWqeAsidUnset = 61,
    ExpectedEqeSizeSet = 62,
    AcControl = 63,
    SoftReset = 64,
    IntsRegister = 65,
    NicInitTxsMem = 66,
    NicInitTmrMem = 67,
    NicClrMem = 68,
    SetHostTime = 69,
    MemoryConsumptionSet = 70,
    DriverVersionSet = 71,
    EarlyWriteRespSet = 72,
}

impl TryFrom<u32> for CpucpPacketId {
    type Error = ProtoError;

    fn try_from(v: u32) -> Result<Self, Self::Error> {
        Ok(match v {
            1 => Self::DisablePciAccess,
            2 => Self::EnablePciAccess,
            3 => Self::TemperatureGet,
            4 => Self::VoltageGet,
            5 => Self::CurrentGet,
            6 => Self::FanSpeedGet,
            7 => Self::PwmGet,
            8 => Self::PwmSet,
            9 => Self::FrequencySet,
            10 => Self::FrequencyGet,
            11 => Self::LedSet,
            12 => Self::I2cWr,
            13 => Self::I2cRd,
            14 => Self::InfoGet,
            15 => Self::FlashProgramRemoved,
            16 => Self::UnmaskRazwiIrq,
            17 => Self::UnmaskRazwiIrqArray,
            18 => Self::Test,
            19 => Self::FrequencyCurrGet,
            20 => Self::MaxPowerGet,
            21 => Self::MaxPowerSet,
            22 => Self::EepromDataGet,
            23 => Self::NicInfoGet,
            24 => Self::TemperatureSet,
            25 => Self::VoltageSet,
            26 => Self::CurrentSet,
            27 => Self::PcieThroughputGet,
            28 => Self::PcieReplayCntGet,
            29 => Self::TotalEnergyGet,
            30 => Self::PllInfoGet,
            31 => Self::NicStatus,
            32 => Self::PowerGet,
            33 => Self::NicPfcSet,
            34 => Self::NicFaultGet,
            35 => Self::NicLpbkSet,
            36 => Self::NicMacCfg,
            37 => Self::MsiInfoSet,
            38 => Self::NicXpcs91RegsGet,
            39 => Self::NicStatRegsGet,
            40 => Self::NicStatRegsClr,
            41 => Self::NicStatRegsAllGet,
            42 => Self::IsIdleCheck,
            43 => Self::HbmReplacedRowsInfoGet,
            44 => Self::HbmPendingRowsStatus,
            45 => Self::PowerSet,
            46 => Self::SecuritySet,
            47 => Self::EngineCoreAsidSet,
            48 => Self::MmuPagesGet,
            49 => Self::SecAttestGet,
            50 => Self::InfoSignedGet,
            51 => Self::NicSetCheckers,
            52 => Self::MonitorDumpGet,
            53 => Self::BinningDone,
            54 => Self::NicWqeAsidSet,
            55 => Self::NicEccIntrsUnmask,
            56 => Self::GenericPassthrough,
            57 => Self::BinningSet,
            58 => Self::ActiveStatusSet,
            59 => Self::NicMacTxReset,
            60 => Self::WdDisable,
            61 => Self::NicWqeAsidUnset,
            62 => Self::ExpectedEqeSizeSet,
            63 => Self::AcControl,
            64 => Self::SoftReset,
            65 => Self::IntsRegister,
            66 => Self::NicInitTxsMem,
            67 => Self::NicInitTmrMem,
            68 => Self::NicClrMem,
            69 => Self::SetHostTime,
            70 => Self::MemoryConsumptionSet,
            71 => Self::DriverVersionSet,
            72 => Self::EarlyWriteRespSet,
            _ => return Err(ProtoError::UnknownVariant(v)),
        })
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpucpPacketRc {
    Success = 0,
    Invalid = 1,
    Fault = 2,
    InvalidPkt = 3,
    InvalidParams = 4,
}

impl TryFrom<u32> for CpucpPacketRc {
    type Error = ProtoError;

    fn try_from(v: u32) -> Result<Self, Self::Error> {
        Ok(match v {
            0 => Self::Success,
            1 => Self::Invalid,
            2 => Self::Fault,
            3 => Self::InvalidPkt,
            4 => Self::InvalidParams,
            _ => return Err(ProtoError::UnknownVariant(v)),
        })
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PllIndex {
    Cpu = 0,
    Pci = 1,
    Nic = 2,
    Dma = 3,
    Mesh = 4,
    Mme = 5,
    Tpc = 6,
    If = 7,
    Sram = 8,
    Ns = 9,
    Hbm = 10,
    Mss = 11,
    Ddr = 12,
    Vid = 13,
    Bank = 14,
    Mmu = 15,
    Ic = 16,
    Mc = 17,
    Emmc = 18,
    D2d = 19,
    Cs = 20,
    C2c = 21,
    Nch = 22,
    C2m = 23,
}

pub const PLL_MAX: usize = 24;

/// Tier B, cpucp_if.h, cpucp_pcie_throughput_attributes. Encoded as a full u32.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcieDirection {
    Tx = 0,
    Rx = 1,
}

/// Supported mapped hwmon GETs. Each channel number is relative to its own sensor class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SensorKind {
    Temperature,
    Voltage,
    Current,
    Fan,
    Pwm,
    Power,
}

/// A decoded, read-only CPUCP scalar request. This enum is never sent over the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Readback {
    Sensor {
        kind: SensorKind,
        channel: u16,
        attr: u16,
    },
    Frequency(u32),
    CurrentFrequency(u32),
    PllOutputs(u16),
    MaxPower,
    PcieThroughput(PcieDirection),
    PcieReplayCount,
    TotalEnergy,
    IdleMask,
    HbmPendingRows,
}

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EqEventId {
    NicStsRequest = 0,
    PwrMode0 = 1,
    PwrMode1 = 2,
    PwrMode2 = 3,
    PwrMode3 = 4,
    PwrBrkEntry = 5,
    PwrBrkExit = 6,
    Heartbeat = 7,
    CpldResetReason = 8,
    CpldShutdown = 9,
    PowerEvtStart = 10,
    PowerEvtEnd = 11,
    ThermalEvtStart = 12,
    ThermalEvtEnd = 13,
    PvtAlarmEvt = 14,
}

/// Queue buffer descriptor (`struct hl_bd`, 16 bytes, Tier B `gaudi2_fw_if` / driver `habanalabs_shared.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HlBd {
    pub ptr: u64,
    pub len: u32,
    pub ctl: u32,
}

/// 24-byte `struct cpucp_packet` (`cpucp_if.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpucpPacket {
    /// Holds `value` (SET), `result` (GET), or `addr` (PQ buffer pointer).
    pub value_or_addr: u64,
    /// `ctl`: opcode bits `[28:16]`, rc bits `[15:12]`.
    pub ctl: u32,
    /// Written with `CPUCP_PACKET_FENCE_VAL` or PI on completion.
    pub fence: u32,
    /// First auxiliary 32-bit word (`sensor_index | (type<<16)`, `pll_index`, `data_max_size`, i2c tuple).
    pub arg0: u32,
    /// Second auxiliary 32-bit word (`port_index`, `macro_index`, `pkt_subidx`, `nonce`).
    pub arg1: u32,
}

impl CpucpPacket {
    pub fn build(opcode: CpucpPacketId, value_or_addr: u64, arg0: u32, arg1: u32) -> Self {
        Self {
            value_or_addr,
            ctl: ((opcode as u32) << CPUCP_PKT_CTL_OPCODE_SHIFT) & CPUCP_PKT_CTL_OPCODE_MASK,
            fence: CPUCP_PACKET_PENDING,
            arg0,
            arg1,
        }
    }

    #[inline]
    pub fn opcode(&self) -> Result<CpucpPacketId, ProtoError> {
        let raw = (self.ctl & CPUCP_PKT_CTL_OPCODE_MASK) >> CPUCP_PKT_CTL_OPCODE_SHIFT;
        CpucpPacketId::try_from(raw)
    }

    #[inline]
    pub fn rc(&self) -> Result<CpucpPacketRc, ProtoError> {
        let raw = (self.ctl & CPUCP_PKT_CTL_RC_MASK) >> CPUCP_PKT_CTL_RC_SHIFT;
        CpucpPacketRc::try_from(raw)
    }

    #[inline]
    pub fn set_rc(&mut self, rc: CpucpPacketRc) {
        self.ctl = (self.ctl & !CPUCP_PKT_CTL_RC_MASK)
            | (((rc as u32) << CPUCP_PKT_CTL_RC_SHIFT) & CPUCP_PKT_CTL_RC_MASK);
    }

    #[inline]
    pub fn sensor_index(&self) -> u16 {
        (self.arg0 & 0xFFFF) as u16
    }

    #[inline]
    pub fn sensor_attr(&self) -> u16 {
        (self.arg0 >> 16) as u16
    }

    /// Decode the mapped GET subset sent by common/{hwmon,firmware_if}.c (Tier B).
    /// The board still checks channel presence, attribute support and PLL numbering.
    /// Unmapped Linux attributes and reset-history operations are intentionally absent.
    pub fn readback(&self) -> Result<Readback, CpucpPacketRc> {
        use CpucpPacketId as Id;
        use CpucpPacketRc::{InvalidParams, InvalidPkt};
        use SensorKind as Kind;

        let op = self.opcode().map_err(|_| InvalidPkt)?;
        let channel = self.sensor_index();
        let attr = self.sensor_attr();
        let selector = self.arg0;
        let request = match op {
            Id::TemperatureGet
            | Id::VoltageGet
            | Id::CurrentGet
            | Id::FanSpeedGet
            | Id::PwmGet
            | Id::PowerGet => {
                if usize::from(channel) >= CPUCP_MAX_SENSORS {
                    return Err(InvalidParams);
                }
                // common/hwmon.c, hl_read with CPU_BOOT_DEV_STS0_MAP_HWMON_EN.
                let kind = match (op, attr) {
                    (Id::TemperatureGet, 0 | 6..=9 | 19 | 22) => Kind::Temperature,
                    (Id::VoltageGet, 0..=2 | 7) => Kind::Voltage,
                    (Id::CurrentGet, 0..=2 | 7) => Kind::Current,
                    (Id::FanSpeedGet, 0 | 2 | 3) => Kind::Fan,
                    (Id::PwmGet, 0 | 1) => Kind::Pwm,
                    (Id::PowerGet, 8 | 9) => Kind::Power,
                    _ => return Err(InvalidParams),
                };
                Readback::Sensor {
                    kind,
                    channel,
                    attr,
                }
            }
            Id::FrequencyGet if selector < PLL_MAP_MAX_BITS as u32 => Readback::Frequency(selector),
            Id::FrequencyCurrGet if selector < PLL_MAP_MAX_BITS as u32 => {
                Readback::CurrentFrequency(selector)
            }
            // pll_type occupies only the low half. The deprecated pll_reg must be zero.
            Id::PllInfoGet if selector < PLL_MAP_MAX_BITS as u32 => Readback::PllOutputs(channel),
            Id::FrequencyGet | Id::FrequencyCurrGet | Id::PllInfoGet => return Err(InvalidParams),
            Id::PcieThroughputGet => Readback::PcieThroughput(match selector {
                0 => PcieDirection::Tx,
                1 => PcieDirection::Rx,
                _ => return Err(InvalidParams),
            }),
            Id::MaxPowerGet => Readback::MaxPower,
            Id::PcieReplayCntGet => Readback::PcieReplayCount,
            Id::TotalEnergyGet => Readback::TotalEnergy,
            Id::IsIdleCheck => Readback::IdleMask,
            Id::HbmPendingRowsStatus => Readback::HbmPendingRows,
            _ => return Err(InvalidPkt),
        };
        if self.ctl & !CPUCP_PKT_CTL_OPCODE_MASK != 0
            || self.value_or_addr != 0
            || self.arg1 != 0
            || (selector != 0
                && matches!(
                    request,
                    Readback::MaxPower
                        | Readback::PcieReplayCount
                        | Readback::TotalEnergy
                        | Readback::IdleMask
                        | Readback::HbmPendingRows
                ))
        {
            return Err(InvalidParams);
        }
        Ok(request)
    }

    #[inline]
    pub fn pll_outputs_encode(o0: u16, o1: u16, o2: u16, o3: u16) -> u64 {
        (o0 as u64) | ((o1 as u64) << 16) | ((o2 as u64) << 32) | ((o3 as u64) << 48)
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { struct_as_bytes(self) }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HlEqHeader {
    pub flags: u16,
    pub size: u16,
    pub ctl: u32,
}

/// Mode-1 aggregated Event Queue header (`struct hl_agg_eq_header`, `cpucp_if.h` L142-150).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HlAggEqHeader {
    pub int_grp_type: u8,
    pub int_comp_type: u8,
    pub die_id: u8,
    pub hdcore_type: u8,
    pub comp_instance: u8,
    pub pad: u8,
    pub event_id: u16,
}

impl HlEqHeader {
    pub fn new(
        event_id: u16,
        mode: u8,
        eq_idx: u16,
        payload_size: u16,
        critical: bool,
        ready: bool,
    ) -> Self {
        let ctl = (if ready { EQ_CTL_READY_MASK } else { 0 })
            | (((mode as u32) << EQ_CTL_EVENT_MODE_SHIFT) & EQ_CTL_EVENT_MODE_MASK)
            | (((event_id as u32) << EQ_CTL_EVENT_TYPE_SHIFT) & EQ_CTL_EVENT_TYPE_MASK)
            | (eq_idx as u32 & EQ_CTL_INDEX_MASK);
        Self {
            flags: if critical {
                EQ_FLAGS_CRITICAL_EVENT_MASK
            } else {
                0
            },
            size: payload_size,
            ctl,
        }
    }

    #[inline]
    pub const fn is_ready(&self) -> bool {
        (self.ctl & EQ_CTL_READY_MASK) != 0
    }

    #[inline]
    pub const fn event_type(&self) -> u16 {
        ((self.ctl & EQ_CTL_EVENT_TYPE_MASK) >> EQ_CTL_EVENT_TYPE_SHIFT) as u16
    }

    #[inline]
    pub const fn index(&self) -> u16 {
        (self.ctl & EQ_CTL_INDEX_MASK) as u16
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HlEqEntry {
    pub hdr: HlEqHeader,
    pub data: [u8; 56],
}

impl Default for HlEqEntry {
    fn default() -> Self {
        Self {
            hdr: HlEqHeader::default(),
            data: [0; 56],
        }
    }
}

impl HlEqEntry {
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { struct_as_bytes(self) }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpucpSensor {
    pub sensor_type: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpucpSecurityInfo {
    pub config: u8,
    pub keys_num: u8,
    pub revoked_keys: u8,
    pub min_svn: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpucpInfo {
    pub sensors: [CpucpSensor; CPUCP_MAX_SENSORS],
    pub kernel_version: [u8; crate::comms::VERSION_MAX_LEN],
    pub rot_binning_mask: u32,
    pub card_type: u32,
    pub card_location: u32,
    pub cpld_version: u32,
    pub infineon_version: u32,
    pub fuse_version: [u8; crate::comms::VERSION_MAX_LEN],
    pub thermal_version: [u8; crate::comms::VERSION_MAX_LEN],
    pub cpucp_version: [u8; crate::comms::VERSION_MAX_LEN],
    pub infineon_second_stage_version: u32,
    pub dram_size: u64,
    pub card_name: [u8; CARD_NAME_MAX_LEN],
    pub tpc_binning_mask: u64,
    pub decoder_binning_mask: u64,
    pub sram_binning: u8,
    pub dram_binning_mask: u8,
    pub memory_repair_flag: u8,
    pub edma_binning_mask: u8,
    pub xbar_binning_mask: u8,
    pub interposer_version: u8,
    pub substrate_version: u8,
    pub eq_health_check_supported: u8,
    pub sec_info: CpucpSecurityInfo,
    pub cpld_timestamp: u32,
    pub pll_map: [u8; PLL_MAP_LEN],
    pub mme_binning_mask: u64,
    pub fw_os_version: [u8; crate::comms::VERSION_MAX_LEN],
}

impl Default for CpucpInfo {
    fn default() -> Self {
        // SAFETY: All fields are zero-valid integers/bytes.
        unsafe { core::mem::zeroed() }
    }
}

impl CpucpInfo {
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { struct_as_bytes(self) }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpucpNicInfo {
    pub mac_addrs: [[u8; ETH_ALEN]; CPUCP_MAX_NICS],
    pub link_mask: [u64; CPUCP_NIC_MASK_ARR_LEN],
    pub pol_tx_mask: [u64; CPUCP_NIC_POLARITY_ARR_LEN],
    pub pol_rx_mask: [u64; CPUCP_NIC_POLARITY_ARR_LEN],
    pub link_ext_mask: [u64; CPUCP_NIC_MASK_ARR_LEN],
    pub qsfp_eeprom: [u8; CPUCP_NIC_QSFP_EEPROM_MAX_LEN],
    pub auto_neg_mask: [u64; CPUCP_NIC_MASK_ARR_LEN],
    pub serdes_type: u16,
    pub tx_swap_map: [u16; CPUCP_MAX_NICS],
    pub reserved: [u8; 6],
}

impl Default for CpucpNicInfo {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

const _: () = {
    assert!(size_of::<HlBd>() == 16);
    assert!(offset_of!(HlBd, ctl) == 12);
    assert!(size_of::<CpucpPacket>() == 24);
    assert!(offset_of!(CpucpPacket, ctl) == 8);
    assert!(offset_of!(CpucpPacket, fence) == 12);
    assert!(offset_of!(CpucpPacket, arg0) == 16);
    assert!(offset_of!(CpucpPacket, arg1) == 20);
    assert!(size_of::<HlEqHeader>() == 8);
    assert!(offset_of!(HlEqHeader, ctl) == 4);
    assert!(size_of::<HlAggEqHeader>() == 8);
    assert!(size_of::<HlEqEntry>() == 64);
    assert!(size_of::<CpucpSensor>() == 8);
    assert!(size_of::<CpucpSecurityInfo>() == 4);
    assert!(size_of::<CpucpInfo>() == 1768);
    assert!(offset_of!(CpucpInfo, dram_size) == 1560);
    assert!(offset_of!(CpucpInfo, mme_binning_mask) == 1632);
    assert!(size_of::<CpucpNicInfo>() == 2232);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_readbacks_use_exact_selectors_and_pending_fence() {
        use CpucpPacketId as Id;
        use CpucpPacketRc::{InvalidParams, InvalidPkt};
        use Readback::*;
        for (op, number, selector, request) in [
            (Id::MaxPowerGet, 20, 0, MaxPower),
            (
                Id::PcieThroughputGet,
                27,
                0,
                PcieThroughput(PcieDirection::Tx),
            ),
            (
                Id::PcieThroughputGet,
                27,
                1,
                PcieThroughput(PcieDirection::Rx),
            ),
            (Id::PcieReplayCntGet, 28, 0, PcieReplayCount),
            (Id::TotalEnergyGet, 29, 0, TotalEnergy),
            (Id::HbmPendingRowsStatus, 44, 0, HbmPendingRows),
            (Id::FrequencyGet, 10, 5, Frequency(5)),
            (Id::FrequencyCurrGet, 19, 6, CurrentFrequency(6)),
            (Id::PllInfoGet, 30, 7, PllOutputs(7)),
            (Id::IsIdleCheck, 42, 0, IdleMask),
        ] {
            let pkt = CpucpPacket::build(op, 0, selector, 0);
            assert_eq!((pkt.ctl, pkt.fence), (number << 16, u32::MAX));
            assert_eq!(pkt.readback(), Ok(request));
            for bad in [
                CpucpPacket {
                    ctl: pkt.ctl | 1,
                    ..pkt
                },
                CpucpPacket {
                    ctl: pkt.ctl | (1 << 31),
                    ..pkt
                },
                CpucpPacket {
                    ctl: pkt.ctl | (1 << 12),
                    ..pkt
                },
                CpucpPacket {
                    arg0: 0x1_0000,
                    ..pkt
                },
                CpucpPacket { arg1: 1, ..pkt },
                CpucpPacket {
                    value_or_addr: 1,
                    ..pkt
                },
            ] {
                assert_eq!(bad.readback(), Err(InvalidParams));
            }
        }
        for op in [Id::FrequencyGet, Id::FrequencyCurrGet, Id::PllInfoGet] {
            assert_eq!(
                CpucpPacket::build(op, 0, 128, 0).readback(),
                Err(InvalidParams)
            );
        }
        assert_eq!(
            CpucpPacket::build(Id::PcieThroughputGet, 0, 2, 0).readback(),
            Err(InvalidParams)
        );
        for op in [
            Id::MaxPowerSet,
            Id::PowerSet,
            Id::PwmSet,
            Id::TemperatureSet,
            Id::FrequencySet,
        ] {
            assert_eq!(CpucpPacket::build(op, 0, 0, 0).readback(), Err(InvalidPkt));
        }
    }

    #[test]
    fn mapped_hwmon_accepts_only_the_driver_read_paths() {
        use CpucpPacketId as Id;
        use SensorKind::*;
        for (op, number, kind, attrs) in [
            (
                Id::TemperatureGet,
                3,
                Temperature,
                &[0, 6, 7, 8, 9, 19, 22][..],
            ),
            (Id::VoltageGet, 4, Voltage, &[0, 1, 2, 7]),
            (Id::CurrentGet, 5, Current, &[0, 1, 2, 7]),
            (Id::FanSpeedGet, 6, Fan, &[0, 2, 3]),
            (Id::PwmGet, 7, Pwm, &[0, 1]),
            (Id::PowerGet, 32, Power, &[8, 9]),
        ] {
            for attr in (0..=26).chain([u16::MAX]) {
                let selector = (u32::from(attr) << 16) | 127;
                let mut pkt = CpucpPacket::build(op, 0, selector, 0);
                assert_eq!(pkt.ctl, number << 16);
                let expected = if attrs.contains(&attr) {
                    Ok(Readback::Sensor {
                        kind,
                        channel: 127,
                        attr,
                    })
                } else {
                    Err(CpucpPacketRc::InvalidParams)
                };
                assert_eq!(pkt.readback(), expected);
                pkt.arg0 += 1;
                assert_eq!(pkt.readback(), Err(CpucpPacketRc::InvalidParams));
            }
        }
    }

    #[test]
    fn cpucp_packet_roundtrip() {
        let mut pkt = CpucpPacket::build(CpucpPacketId::Test, 0, 0x0004_0001, 7);
        assert_eq!(pkt.opcode(), Ok(CpucpPacketId::Test));
        assert_eq!(pkt.sensor_index(), 1);
        assert_eq!(pkt.sensor_attr(), 4);
        pkt.set_rc(CpucpPacketRc::Success);
        pkt.fence = CPUCP_PACKET_FENCE_VAL;
        assert_eq!(pkt.rc(), Ok(CpucpPacketRc::Success));
        assert_eq!(pkt.opcode(), Ok(CpucpPacketId::Test));
    }

    #[test]
    fn eq_header_bitfields() {
        let hdr = HlEqHeader::new(EqEventId::Heartbeat as u16, 0, 12, 0, false, true);
        assert!(hdr.is_ready());
        assert_eq!(hdr.event_type(), EqEventId::Heartbeat as u16);
        assert_eq!(hdr.index(), 12);
    }
}
