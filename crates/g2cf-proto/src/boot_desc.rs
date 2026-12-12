//! Boot pointers (`NXT0`/`PTR`), FIT security descriptors (`HFIT`), cold-reset, and ROM status ABI.
//!
//! Sources (Tier B):
//! - `embedded/specs/hl_boot_desc.h`
//! - `fwl/hlshared/include/hl_fit_if.h`
//! - `fwl/hlshared/include/hl_sec_if.h`
//! - `fwl/hlshared/include/gaudi2/gaudi2_fw_if.h`
//! - `embedded/arcboot/include/arcboot.h`

use core::mem::size_of;

use crate::crc::{SPI_BLOCK_DATA_MAX, SPI_BLOCK_SIZE, verify_spi_chunk};
use crate::{ProtoError, read_u16_le, read_u32_le, struct_as_bytes};

/// `"NXT\0"` in `struct hl_fw_boot_ptrs` (`hl_boot_desc.h`).
pub const HL_FW_BOOT_MAGIC: u32 = 0x4E58_5400;
/// Base of `"PTR\0" | <hl_fw_img_type>` in `struct hl_fw_img_desc`.
pub const HL_FW_IMG_DESC_MAGIC: u32 = 0x5054_5200;
pub const HL_FW_IMG_DESC_CUR_VER: u32 = 2;
pub const HL_CHKSUM_SIZE: usize = 32;

/// `"HVBH"` Habana Volatile Boot Header.
pub const HL_BOOT_INFO_MAGIC: u32 = 0x4842_5648;
/// `"HFIT"` in `struct hl_fit_sec_desc` (`hl_fit_if.h`).
pub const FIT_SEC_MAGIC: u32 = 0x4846_4954;
pub const FIT_SEC_DESC_VER_MAJOR: u16 = 1;
pub const FIT_SEC_DESC_VER_MINOR: u16 = 0;
pub const FIT_PUB_KEY_SIZE: usize = 3144;
pub const FIT_SIGNATURE_SIZE: usize = 384;
pub const FIT_SEC_DESC_SIZE: usize = 3552;

/// SPI flash slot layout (`gaudi2-spi-boot-chain-1.24.1` B3, `arcboot_export.h`).
pub const FLASH_EFUSE_OFFSET: u32 = 0x1_0000;
pub const FLASH_SLOT_PRI_OFFSET: u32 = 0x2_0000;
pub const FLASH_PPBOOT_PRI_OFFSET: u32 = 0x3_0000;
pub const FLASH_SLOT_SEC_OFFSET: u32 = 0x4_0000;
pub const FLASH_PPBOOT_SEC_OFFSET: u32 = 0x5_0000;
pub const FLASH_IMG_PTR_OFFSET: u32 = 0x6_0000;
pub const FLASH_IMAGE_SWITCH_OFFSET: u32 = FLASH_IMG_PTR_OFFSET + 4096; // 0x6_1000
pub const FLASH_PREBOOT_PRI_OFFSET: u32 = 0x8_0000;
pub const FLASH_PREBOOT_SEC_OFFSET: u32 = 0xD_0000;
pub const FLASH_FAKE_SEC_OFFSET: u32 = 0x17_00E8;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HlFwImgType {
    Root = 0,
    Preboot = 1,
    Uboot = 2,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gaudi2FwStatus {
    PidUp = 0x01,
    ArmUp = 0x02,
    MgmtUp = 0x03,
    Last = 0xFF,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gaudi2RstSrc {
    Cold = 1,
    Manual = 2,
    Prstn = 4,
    Soft = 8,
    Wd = 16,
    FwAll = 32,
    SwAll = 64,
    Flr = 128,
    EccDerr = 256,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HlFwBootPtrsHeader {
    pub next: u32,
    pub mod_ptr: u32,
    pub magic: u32,
    pub count: u32,
}

impl HlFwBootPtrsHeader {
    pub fn parse(bytes: &[u8]) -> Result<(Self, &[u8]), ProtoError> {
        if bytes.len() < size_of::<Self>() {
            return Err(ProtoError::BufferTooSmall {
                expected: size_of::<Self>(),
                actual: bytes.len(),
            });
        }
        let magic = read_u32_le(bytes, 8);
        if (magic & 0xFFFF_FF00) != HL_FW_BOOT_MAGIC {
            return Err(ProtoError::InvalidMagic {
                expected: HL_FW_BOOT_MAGIC,
                actual: magic,
            });
        }
        let hdr = Self {
            next: read_u32_le(bytes, 0),
            mod_ptr: read_u32_le(bytes, 4),
            magic,
            count: read_u32_le(bytes, 12),
        };
        Ok((hdr, &bytes[size_of::<Self>()..]))
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HlFwImgDesc {
    pub magic: u32,
    pub desc_ver: u32,
    pub idx: u32,
    pub offset: [u32; 2],
    pub size: [u32; 2],
    pub load_high: [u32; 2],
    pub load_low: [u32; 2],
    pub chksum: [[u8; HL_CHKSUM_SIZE]; 2],
}

impl HlFwImgDesc {
    pub fn parse(bytes: &[u8]) -> Result<Self, ProtoError> {
        if bytes.len() < size_of::<Self>() {
            return Err(ProtoError::BufferTooSmall {
                expected: size_of::<Self>(),
                actual: bytes.len(),
            });
        }
        let magic = read_u32_le(bytes, 0);
        if (magic & 0xFFFF_FF00) != HL_FW_IMG_DESC_MAGIC {
            return Err(ProtoError::InvalidMagic {
                expected: HL_FW_IMG_DESC_MAGIC,
                actual: magic,
            });
        }
        let mut chksum = [[0u8; HL_CHKSUM_SIZE]; 2];
        chksum[0].copy_from_slice(&bytes[44..76]);
        chksum[1].copy_from_slice(&bytes[76..108]);
        Ok(Self {
            magic,
            desc_ver: read_u32_le(bytes, 4),
            idx: read_u32_le(bytes, 8),
            offset: [read_u32_le(bytes, 12), read_u32_le(bytes, 16)],
            size: [read_u32_le(bytes, 20), read_u32_le(bytes, 24)],
            load_high: [read_u32_le(bytes, 28), read_u32_le(bytes, 32)],
            load_low: [read_u32_le(bytes, 36), read_u32_le(bytes, 40)],
            chksum,
        })
    }

    #[inline]
    pub const fn load_addr(&self, slot: usize) -> u64 {
        ((self.load_high[slot] as u64) << 32) | (self.load_low[slot] as u64)
    }
}

/// Decoded `struct hl_fit_sec_desc` (3552 bytes, `hl_fit_if.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HlFitSecDesc {
    pub magic_number: u32,
    pub desc_version_min: u16,
    pub desc_version_maj: u16,
    pub desc_size: u32,
    pub img_size: u32,
    pub sec_version: u16,
    pub key_num: u16,
    pub reserved: [u8; 4],
    pub pub_key: [u8; FIT_PUB_KEY_SIZE],
    pub signature: [u8; FIT_SIGNATURE_SIZE],
}

impl Default for HlFitSecDesc {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

impl HlFitSecDesc {
    pub fn parse(bytes: &[u8]) -> Result<Self, ProtoError> {
        if bytes.len() < FIT_SEC_DESC_SIZE {
            return Err(ProtoError::BufferTooSmall {
                expected: FIT_SEC_DESC_SIZE,
                actual: bytes.len(),
            });
        }
        let magic_number = read_u32_le(bytes, 0);
        if magic_number != FIT_SEC_MAGIC {
            return Err(ProtoError::InvalidMagic {
                expected: FIT_SEC_MAGIC,
                actual: magic_number,
            });
        }
        let desc_size = read_u32_le(bytes, 8);
        if (desc_size as usize) != FIT_SEC_DESC_SIZE {
            return Err(ProtoError::InvalidSize {
                expected: FIT_SEC_DESC_SIZE,
                actual: desc_size as usize,
            });
        }
        let mut out = Self {
            magic_number,
            desc_version_min: read_u16_le(bytes, 4),
            desc_version_maj: read_u16_le(bytes, 6),
            desc_size,
            img_size: read_u32_le(bytes, 12),
            sec_version: read_u16_le(bytes, 16),
            key_num: read_u16_le(bytes, 18),
            reserved: [bytes[20], bytes[21], bytes[22], bytes[23]],
            pub_key: [0; FIT_PUB_KEY_SIZE],
            signature: [0; FIT_SIGNATURE_SIZE],
        };
        out.pub_key.copy_from_slice(&bytes[24..24 + FIT_PUB_KEY_SIZE]);
        out.signature
            .copy_from_slice(&bytes[24 + FIT_PUB_KEY_SIZE..FIT_SEC_DESC_SIZE]);
        Ok(out)
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { struct_as_bytes(self) }
    }
}

/// Decoded `struct gaudi2_cold_rst_data` (`mmPSOC_GLOBAL_CONF_COLD_RST_FLOPS_2`, `gaudi2_fw_if.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Gaudi2ColdRstData(pub u32);

impl Gaudi2ColdRstData {
    #[inline]
    pub const fn recovery_flag(self) -> bool {
        (self.0 & 1) != 0
    }
    #[inline]
    pub const fn validation_flag(self) -> bool {
        (self.0 & (1 << 1)) != 0
    }
    #[inline]
    pub const fn efuse_read_flag(self) -> bool {
        (self.0 & (1 << 2)) != 0
    }
    #[inline]
    pub const fn spsram_init_done(self) -> bool {
        (self.0 & (1 << 3)) != 0
    }
    #[inline]
    pub const fn fake_security_enable(self) -> bool {
        (self.0 & (1 << 4)) != 0
    }
    #[inline]
    pub const fn bist_skip_enable(self) -> bool {
        (self.0 & (1 << 5)) != 0
    }
    #[inline]
    pub const fn wd_rst_cause_arm(self) -> bool {
        (self.0 & (1 << 9)) != 0
    }
    #[inline]
    pub const fn wd_rst_cause_arcpid(self) -> bool {
        (self.0 & (1 << 10)) != 0
    }
}

/// ARM <-> ARC1 FIFO boot-status relay word (`struct gaudi2_boot_if_fifo_msg`, `gaudi2_fw_if.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Gaudi2BootIfFifoMsg(pub u32);

impl Gaudi2BootIfFifoMsg {
    pub const fn new(
        boot_status: u8,
        is_status: bool,
        err_set: bool,
        err_clr: bool,
        dev_sts_set: bool,
        dev_sts_clr: bool,
    ) -> Self {
        let b2 = (is_status as u32)
            | ((err_set as u32) << 1)
            | ((err_clr as u32) << 2)
            | ((dev_sts_set as u32) << 3)
            | ((dev_sts_clr as u32) << 4);
        Self((boot_status as u32) | (b2 << 16))
    }

    #[inline]
    pub const fn boot_status(self) -> u8 {
        (self.0 & 0xFF) as u8
    }
    #[inline]
    pub const fn is_status(self) -> bool {
        (self.0 & (1 << 16)) != 0
    }
    #[inline]
    pub const fn err_set(self) -> bool {
        (self.0 & (1 << 17)) != 0
    }
    #[inline]
    pub const fn err_clr(self) -> bool {
        (self.0 & (1 << 18)) != 0
    }
    #[inline]
    pub const fn dev_sts_set(self) -> bool {
        (self.0 & (1 << 19)) != 0
    }
    #[inline]
    pub const fn dev_sts_clr(self) -> bool {
        (self.0 & (1 << 20)) != 0
    }
}

const SPI_PREBOOT_CHUNK_LEN_STRIDE: usize = SPI_BLOCK_DATA_MAX + 4; // 0xFFF4

/// Presence/verification classification for a single SPI flash slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpiSlotState {
    Verified,
    Erased,
    OutOfBounds,
    InvalidHeader,
    CrcFailed,
}

impl SpiSlotState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Verified => "VERIFIED",
            Self::Erased => "ERASED",
            Self::OutOfBounds => "OUT_OF_BOUNDS",
            Self::InvalidHeader => "INVALID_HDR",
            Self::CrcFailed => "CRC_FAIL",
        }
    }
}

/// Decoded `ppboot` image head located at `<slot> + 0x10000` (`0x30000` / `0x50000`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PpbootSlotInfo {
    pub offset: u32,
    pub image_size_word: u32,
    pub fw_version_word: u32,
}

impl PpbootSlotInfo {
    #[inline]
    pub const fn is_erased(self) -> bool {
        self.image_size_word == 0 || self.image_size_word == u32::MAX
    }

    /// Decode `(sec_svn, major, minor, subminor)` from `fw_version_word` (e.g. `0x0B01_1800` -> `(11, 1, 24, 0)`).
    #[inline]
    pub const fn fw_version_parts(self) -> (u8, u8, u8, u8) {
        let sec = ((self.fw_version_word >> 24) & 0xFF) as u8;
        let maj = ((self.fw_version_word >> 16) & 0xFF) as u8;
        let min = ((self.fw_version_word >> 8) & 0xFF) as u8;
        let sub = (self.fw_version_word & 0xFF) as u8;
        (sec, maj, min, sub)
    }
}

/// Multi-block B7 CRC-32 verification summary for one SPI `preboot` slot (`0x80000` / `0xD0000`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpiPrebootSlotReport {
    pub offset: u32,
    pub raw_len_header: u32,
    pub payload_bytes: usize,
    pub blocks: usize,
    pub state: SpiSlotState,
    pub first_error: Option<ProtoError>,
}

/// Zero-allocation offline report produced by inspecting a Gaudi2 SPI flash dump.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpiDumpReport {
    pub total_bytes: usize,
    pub erom_hdr: Option<HlFwBootPtrsHeader>,
    pub erom_descs: [Option<HlFwImgDesc>; 3],
    pub efuse_words: Option<[u32; 4]>,
    pub img_ptr_hdr: Option<HlFwBootPtrsHeader>,
    pub img_ptrs: [u32; 5],
    pub image_switch: Option<u32>,
    pub ppboot_pri: Option<PpbootSlotInfo>,
    pub ppboot_sec: Option<PpbootSlotInfo>,
    pub preboot_pri: SpiPrebootSlotReport,
    pub preboot_sec: SpiPrebootSlotReport,
    pub fake_sec_raw: Option<[u32; 5]>,
    pub hfit_count: usize,
    pub hfit_offsets: [u32; 4],
}

impl SpiDumpReport {
    #[inline]
    pub const fn active_slot_is_secondary(&self) -> bool {
        matches!(self.image_switch, Some(v) if v != 0 && v != u32::MAX)
    }
}

fn read_opt_u32_le(flash: &[u8], off: usize) -> Option<u32> {
    if off.checked_add(4)? <= flash.len() {
        Some(read_u32_le(flash, off))
    } else {
        None
    }
}

fn inspect_ppboot_slot(flash: &[u8], slot_head_offset: u32) -> Option<PpbootSlotInfo> {
    let pp_off = slot_head_offset.checked_add(0x1_0000)?;
    let off = pp_off as usize;
    if off.checked_add(8)? > flash.len() {
        return None;
    }
    Some(PpbootSlotInfo {
        offset: pp_off,
        image_size_word: read_u32_le(flash, off),
        fw_version_word: read_u32_le(flash, off + 4),
    })
}

/// Verify multi-block B7 word-swapped BE CRC-32 framing at a SPI `preboot` offset (`0x80000` / `0xD0000`).
pub fn verify_spi_preboot_slot(flash: &[u8], offset: u32) -> SpiPrebootSlotReport {
    let off = offset as usize;
    if off.saturating_add(8) > flash.len() {
        return SpiPrebootSlotReport {
            offset,
            raw_len_header: 0,
            payload_bytes: 0,
            blocks: 0,
            state: SpiSlotState::OutOfBounds,
            first_error: Some(ProtoError::BufferTooSmall {
                expected: off.saturating_add(8),
                actual: flash.len(),
            }),
        };
    }

    let raw_len_header = read_u32_le(flash, off);
    if raw_len_header == 0 || raw_len_header == u32::MAX {
        return SpiPrebootSlotReport {
            offset,
            raw_len_header,
            payload_bytes: 0,
            blocks: 0,
            state: SpiSlotState::Erased,
            first_error: None,
        };
    }

    let len = raw_len_header as usize;
    let full_blocks = len / SPI_PREBOOT_CHUNK_LEN_STRIDE;
    let rem = len % SPI_PREBOOT_CHUNK_LEN_STRIDE;
    let total_blocks = full_blocks + usize::from(rem > 0);

    // Reject empty or wildly oversized/unaligned length headers before walking flash blocks.
    if total_blocks == 0 || total_blocks > 32 || (rem != 0 && (rem < 8 || !rem.is_multiple_of(4))) {
        return SpiPrebootSlotReport {
            offset,
            raw_len_header,
            payload_bytes: 0,
            blocks: 0,
            state: SpiSlotState::InvalidHeader,
            first_error: Some(ProtoError::InvalidSize {
                expected: SPI_PREBOOT_CHUNK_LEN_STRIDE,
                actual: len,
            }),
        };
    }

    let mut payload_bytes = 0usize;
    let mut k = 0usize;
    while k < full_blocks {
        let blk_start = off + k * SPI_BLOCK_SIZE;
        let Some(blk_end) = blk_start.checked_add(SPI_BLOCK_SIZE) else {
            return SpiPrebootSlotReport {
                offset,
                raw_len_header,
                payload_bytes,
                blocks: k,
                state: SpiSlotState::OutOfBounds,
                first_error: Some(ProtoError::OutOfRange),
            };
        };
        if blk_end > flash.len() {
            return SpiPrebootSlotReport {
                offset,
                raw_len_header,
                payload_bytes,
                blocks: k,
                state: SpiSlotState::OutOfBounds,
                first_error: Some(ProtoError::BufferTooSmall {
                    expected: blk_end,
                    actual: flash.len(),
                }),
            };
        }
        match verify_spi_chunk(&flash[blk_start..blk_end]) {
            Ok(data) => payload_bytes += data.len(),
            Err(err) => {
                return SpiPrebootSlotReport {
                    offset,
                    raw_len_header,
                    payload_bytes,
                    blocks: k + 1,
                    state: SpiSlotState::CrcFailed,
                    first_error: Some(err),
                };
            }
        }
        k += 1;
    }

    if rem > 0 {
        let tail_start = off + full_blocks * SPI_BLOCK_SIZE;
        let tail_end = tail_start + rem;
        if tail_end > flash.len() {
            return SpiPrebootSlotReport {
                offset,
                raw_len_header,
                payload_bytes,
                blocks: full_blocks,
                state: SpiSlotState::OutOfBounds,
                first_error: Some(ProtoError::BufferTooSmall {
                    expected: tail_end,
                    actual: flash.len(),
                }),
            };
        }
        match verify_spi_chunk(&flash[tail_start..tail_end]) {
            Ok(data) => payload_bytes += data.len(),
            Err(err) => {
                return SpiPrebootSlotReport {
                    offset,
                    raw_len_header,
                    payload_bytes,
                    blocks: total_blocks,
                    state: SpiSlotState::CrcFailed,
                    first_error: Some(err),
                };
            }
        }
    }

    SpiPrebootSlotReport {
        offset,
        raw_len_header,
        payload_bytes,
        blocks: total_blocks,
        state: SpiSlotState::Verified,
        first_error: None,
    }
}

/// Inspect a Gaudi2 SPI NOR dump across pointers, eROM, ppboot heads, B7 preboot slots, and HFIT trailers.
pub fn inspect_spi_image(flash: &[u8]) -> SpiDumpReport {
    let mut erom_descs = [None, None, None];
    let erom_hdr = HlFwBootPtrsHeader::parse(flash).ok().map(|(hdr, rest)| {
        let n = (hdr.count as usize).min(3);
        let desc_sz = size_of::<HlFwImgDesc>();
        let ptrs_bytes = (hdr.count as usize).saturating_mul(4);
        let mut i = 0;
        while i < n {
            let start = ptrs_bytes + i * desc_sz;
            if start.saturating_add(desc_sz) <= rest.len() {
                erom_descs[i] = HlFwImgDesc::parse(&rest[start..]).ok();
            }
            i += 1;
        }
        hdr
    });

    let efuse_off = FLASH_EFUSE_OFFSET as usize;
    let efuse_words = if efuse_off + 16 <= flash.len() {
        Some([
            read_u32_le(flash, efuse_off),
            read_u32_le(flash, efuse_off + 4),
            read_u32_le(flash, efuse_off + 8),
            read_u32_le(flash, efuse_off + 12),
        ])
    } else {
        None
    };

    let mut img_ptrs = [0u32; 5];
    let img_ptr_hdr = flash
        .get(FLASH_IMG_PTR_OFFSET as usize..)
        .and_then(|slice| HlFwBootPtrsHeader::parse(slice).ok())
        .map(|(hdr, rest)| {
            let n = (hdr.count as usize).min(5);
            let mut i = 0;
            while i < n {
                if (i + 1) * 4 <= rest.len() {
                    img_ptrs[i] = read_u32_le(rest, i * 4);
                }
                i += 1;
            }
            hdr
        });

    let image_switch = read_opt_u32_le(flash, FLASH_IMAGE_SWITCH_OFFSET as usize);

    let pri_slot = if img_ptrs[0] != 0 && img_ptrs[0] != u32::MAX {
        img_ptrs[0]
    } else {
        FLASH_SLOT_PRI_OFFSET
    };
    let sec_slot = if img_ptrs[1] != 0 && img_ptrs[1] != u32::MAX {
        img_ptrs[1]
    } else {
        FLASH_SLOT_SEC_OFFSET
    };
    let pre_pri_off = if img_ptrs[3] != 0 && img_ptrs[3] != u32::MAX {
        img_ptrs[3]
    } else {
        FLASH_PREBOOT_PRI_OFFSET
    };
    let pre_sec_off = if img_ptrs[4] != 0 && img_ptrs[4] != u32::MAX {
        img_ptrs[4]
    } else {
        FLASH_PREBOOT_SEC_OFFSET
    };

    let fake_off = FLASH_FAKE_SEC_OFFSET as usize;
    let fake_sec_raw = if fake_off + 20 <= flash.len() {
        Some([
            read_u32_le(flash, fake_off),
            read_u32_le(flash, fake_off + 4),
            read_u32_le(flash, fake_off + 8),
            read_u32_le(flash, fake_off + 12),
            read_u32_le(flash, fake_off + 16),
        ])
    } else {
        None
    };

    let mut hfit_offsets = [0u32; 4];
    let mut hfit_count = 0usize;
    let mut pos = 0usize;
    while pos + FIT_SEC_DESC_SIZE <= flash.len() && hfit_count < 4 {
        if read_u32_le(flash, pos) == FIT_SEC_MAGIC && HlFitSecDesc::parse(&flash[pos..]).is_ok() {
            hfit_offsets[hfit_count] = pos as u32;
            hfit_count += 1;
            pos += FIT_SEC_DESC_SIZE;
            continue;
        }
        pos += 4;
    }

    SpiDumpReport {
        total_bytes: flash.len(),
        erom_hdr,
        erom_descs,
        efuse_words,
        img_ptr_hdr,
        img_ptrs,
        image_switch,
        ppboot_pri: inspect_ppboot_slot(flash, pri_slot),
        ppboot_sec: inspect_ppboot_slot(flash, sec_slot),
        preboot_pri: verify_spi_preboot_slot(flash, pre_pri_off),
        preboot_sec: verify_spi_preboot_slot(flash, pre_sec_off),
        fake_sec_raw,
        hfit_count,
        hfit_offsets,
    }
}

/// Encode a `preboot` body into `out` using Gaudi2 `[len: u32]` + 64 KiB B7-CRC SPI framing.
///
/// `body` starts immediately after the 4-byte `len` header (which this function prepends and folds
/// into chunk 0). `out` must hold all encoded blocks (1 block = up to `SPI_BLOCK_SIZE` bytes).
pub fn encode_spi_preboot_slot(body: &[u8], out: &mut [u8]) -> Result<usize, ProtoError> {
    if body.is_empty() || !body.len().is_multiple_of(4) {
        return Err(ProtoError::InvalidSize {
            expected: 4,
            actual: body.len(),
        });
    }
    let total_data = 4 + body.len();
    let full_blocks = total_data / SPI_BLOCK_DATA_MAX;
    let rem = total_data % SPI_BLOCK_DATA_MAX;
    let total_blocks = full_blocks + usize::from(rem > 0);
    let required_out = full_blocks * SPI_BLOCK_SIZE + if rem > 0 { rem + 4 } else { 0 };
    if required_out > out.len() {
        return Err(ProtoError::BufferTooSmall {
            expected: required_out,
            actual: out.len(),
        });
    }
    let len_hdr = (total_data + total_blocks * 4) as u32;

    let mut data_pos = 0usize;
    let mut out_pos = 0usize;

    while data_pos < total_data {
        let take = (total_data - data_pos).min(SPI_BLOCK_DATA_MAX);
        let blk_len = if take == SPI_BLOCK_DATA_MAX {
            SPI_BLOCK_SIZE
        } else {
            take + 4
        };
        let blk = &mut out[out_pos..out_pos + blk_len];
        if data_pos == 0 {
            blk[..4].copy_from_slice(&len_hdr.to_le_bytes());
            let body_take = take - 4;
            blk[4..take].copy_from_slice(&body[..body_take]);
        } else {
            let body_off = data_pos - 4;
            blk[..take].copy_from_slice(&body[body_off..body_off + take]);
        }
        let crc = crate::crc::spi_dma_crc32(&blk[..take]);
        blk[take..take + 4].copy_from_slice(&crc.to_be_bytes());
        if blk_len > take + 4 {
            blk[take + 4..blk_len].fill(0);
        }
        out_pos += blk_len;
        data_pos += take;
    }

    Ok(out_pos)
}

const _: () = {
    assert!(size_of::<HlFwBootPtrsHeader>() == 16);
    assert!(size_of::<HlFwImgDesc>() == 108);
    assert!(size_of::<HlFitSecDesc>() == FIT_SEC_DESC_SIZE);
};

#[cfg(test)]
mod tests {
    extern crate std;
    use std::vec;

    use super::*;

    #[test]
    fn fifo_msg_and_cold_rst_bits() {
        let msg = Gaudi2BootIfFifoMsg::new(7, true, false, false, true, false);
        assert_eq!(msg.boot_status(), 7);
        assert!(msg.is_status());
        assert!(msg.dev_sts_set());
        assert!(!msg.err_set());

        let rst = Gaudi2ColdRstData(0b1_1010);
        assert!(!rst.recovery_flag());
        assert!(rst.validation_flag());
        assert!(rst.spsram_init_done());
        assert!(rst.fake_security_enable());
    }

    #[test]
    fn fit_sec_desc_parse_roundtrip() {
        let mut desc = HlFitSecDesc {
            magic_number: FIT_SEC_MAGIC,
            desc_version_min: FIT_SEC_DESC_VER_MINOR,
            desc_version_maj: FIT_SEC_DESC_VER_MAJOR,
            desc_size: FIT_SEC_DESC_SIZE as u32,
            img_size: 4096,
            sec_version: 11,
            key_num: 1,
            ..Default::default()
        };
        desc.pub_key[0] = 0xAA;
        desc.signature[383] = 0x55;
        let parsed = HlFitSecDesc::parse(desc.as_bytes()).unwrap();
        assert_eq!(parsed.img_size, 4096);
        assert_eq!(parsed.sec_version, 11);
        assert_eq!(parsed.pub_key[0], 0xAA);
        assert_eq!(parsed.signature[383], 0x55);
    }

    #[test]
    fn inspect_synthetic_spi_dump_multiblock_and_tamper() {
        let mut flash = vec![0xFFu8; 0x20_0000];

        // 0x60000: NXT0 header + 5 slot pointers
        let ptr_off = FLASH_IMG_PTR_OFFSET as usize;
        flash[ptr_off + 8..ptr_off + 12].copy_from_slice(&HL_FW_BOOT_MAGIC.to_le_bytes());
        flash[ptr_off + 12..ptr_off + 16].copy_from_slice(&5u32.to_le_bytes());
        let ptrs = [
            FLASH_SLOT_PRI_OFFSET,
            FLASH_SLOT_SEC_OFFSET,
            FLASH_EFUSE_OFFSET,
            FLASH_PREBOOT_PRI_OFFSET,
            FLASH_PREBOOT_SEC_OFFSET,
        ];
        for (i, val) in ptrs.iter().enumerate() {
            let p = ptr_off + 16 + i * 4;
            flash[p..p + 4].copy_from_slice(&val.to_le_bytes());
        }

        // 0x61000: image_switch = 0 (primary active)
        let sw = FLASH_IMAGE_SWITCH_OFFSET as usize;
        flash[sw..sw + 4].copy_from_slice(&0u32.to_le_bytes());

        // 0x30000 / 0x50000: ppboot slot heads (size + 0x0B011800 sec-11 v1.24.0)
        for off in [FLASH_PPBOOT_PRI_OFFSET, FLASH_PPBOOT_SEC_OFFSET] {
            let o = off as usize;
            flash[o..o + 4].copy_from_slice(&0xB2D0u32.to_le_bytes());
            flash[o + 4..o + 8].copy_from_slice(&0x0B01_1800u32.to_le_bytes());
        }

        // 0x80000: multi-block B7 preboot image (> 64 KiB)
        let preboot_body = vec![0xA5u8; SPI_BLOCK_DATA_MAX + 64];
        let written_pri = encode_spi_preboot_slot(
            &preboot_body,
            &mut flash[FLASH_PREBOOT_PRI_OFFSET as usize..],
        )
        .unwrap();
        assert!(written_pri > SPI_BLOCK_SIZE);

        // 0xD0000: single-block secondary preboot
        let sec_body = vec![0x3Cu8; 1024];
        encode_spi_preboot_slot(&sec_body, &mut flash[FLASH_PREBOOT_SEC_OFFSET as usize..]).unwrap();

        // 0x1700E8: inverted fake-security record
        let fake_off = FLASH_FAKE_SEC_OFFSET as usize;
        flash[fake_off..fake_off + 4].copy_from_slice(&(!0x1122_3344u32).to_le_bytes());

        // Embedded HFIT security descriptor at 0x180000
        let hfit = HlFitSecDesc {
            magic_number: FIT_SEC_MAGIC,
            desc_version_maj: FIT_SEC_DESC_VER_MAJOR,
            desc_version_min: FIT_SEC_DESC_VER_MINOR,
            desc_size: FIT_SEC_DESC_SIZE as u32,
            img_size: 4096,
            sec_version: 11,
            key_num: 1,
            ..Default::default()
        };
        flash[0x18_0000..0x18_0000 + FIT_SEC_DESC_SIZE].copy_from_slice(hfit.as_bytes());

        let rep = inspect_spi_image(&flash);
        assert_eq!(rep.img_ptrs, ptrs);
        assert!(!rep.active_slot_is_secondary());
        let pp = rep.ppboot_pri.unwrap();
        assert_eq!(pp.fw_version_parts(), (11, 1, 24, 0));
        assert_eq!(rep.preboot_pri.state, SpiSlotState::Verified);
        assert_eq!(rep.preboot_pri.blocks, 2);
        assert_eq!(rep.preboot_pri.payload_bytes, SPI_BLOCK_DATA_MAX + 68);
        assert_eq!(rep.preboot_sec.state, SpiSlotState::Verified);
        assert_eq!(rep.preboot_sec.blocks, 1);
        assert_eq!(!rep.fake_sec_raw.unwrap()[0], 0x1122_3344);
        assert_eq!(rep.hfit_count, 1);
        assert_eq!(rep.hfit_offsets[0], 0x18_0000);

        // Corrupt a byte inside secondary preboot and switch to secondary
        flash[FLASH_PREBOOT_SEC_OFFSET as usize + 32] ^= 0xFF;
        flash[sw..sw + 4].copy_from_slice(&1u32.to_le_bytes());
        let rep2 = inspect_spi_image(&flash);
        assert!(rep2.active_slot_is_secondary());
        assert_eq!(rep2.preboot_sec.state, SpiSlotState::CrcFailed);
        assert!(matches!(rep2.preboot_sec.first_error, Some(ProtoError::CrcMismatch { .. })));
    }
}
