//! Gaudi2 SoC 53-bit fabric physical address space, 40-bit Cortex-A53 physical map,
//! and ARCv2 32-bit local maps.
//!
//! Sources (Tier B & Tier C):
//! - `drivers/accel/habanalabs/include/gaudi2/gaudi2.h` (Tier B — 53-bit PCIe/fabric addresses)
//! - `fwl/hlshared/include/gaudi2/address_space.h` (Tier B — 53-bit PCIe/fabric addresses)
//! - `embedded/arcboot/gaudi2_arc_gnu/soc.h`, `arcboot_rom.lds` (Tier B — ARC boot map)
//! - `dependencies/qman_fw/engines-arc/include/gaudi2_arc_common_packets.h` (Tier B — ARC regions)
//! - Shipped FW `1.24.1-482` `boot-uboot.bin` & `gaudi2-fit.itb` `/images/fdt-1` (Tier C — A53 40-bit PA map)

use crate::ProtoError;

// === PCIe BARs & 64-bit SoC Physical Windows ===

pub const SRAM_CFG_BAR_ID: u8 = 0;
pub const MSIX_BAR_ID: u8 = 2;
pub const DRAM_BAR_ID: u8 = 4;

pub const CFG_BAR_SIZE: u64 = 0x1000_0000; // 256 MiB
pub const MSIX_BAR_SIZE: u64 = 0x4000; // 16 KiB

pub const STM_FLASH_BASE_ADDR: u64 = 0x1000_007F_F400_0000;
pub const STM_FLASH_SIZE: u64 = 0x0200_0000; // 32 MiB

pub const SPI_FLASH_BASE_ADDR: u64 = 0x1000_007F_F600_0000;
pub const SPI_FLASH_SIZE: u64 = 0x0100_0000; // 16 MiB (2 MiB populated on Gaudi2)
pub const GAUDI2_SPI_VALID_SIZE: u32 = 0x0020_0000;
pub const GAUDI2_SPI_VALID_MASK: u32 = 0x001F_FFFF;

pub const SCRATCHPAD_SRAM_ADDR: u64 = 0x1000_007F_F7FE_0000;
pub const SCRATCHPAD_SRAM_SIZE: u64 = 0x1_0000; // 64 KiB

pub const PCIE_FW_SRAM_ADDR: u64 = 0x1000_007F_F7FF_0000;
pub const PCIE_FW_SRAM_SIZE: u64 = 0x8000; // 32 KiB

pub const CFG_BASE: u64 = 0x1000_007F_F800_0000;
pub const CFG_SIZE: u64 = 0x0800_0000; // 96 MiB CFG + 32 MiB DBG
pub const CFG_REGION_SIZE: u64 = 0x0C00_0000; // 192 MiB

pub const BAR0_RSRVD_BASE_ADDR: u64 = 0x1000_FFFF_FC00_0000;
pub const BAR0_RSRVD_SIZE: u64 = 0x0100_0000; // 16 MiB

pub const SRAM_BASE_ADDR: u64 = 0x1000_FFFF_FD00_0000;
pub const SRAM_SIZE: u64 = 0x0300_0000; // 48 MiB

pub const DRAM_PHYS_BASE: u64 = 0x1001_0000_0000_0000;
pub const DRAM_RSVD_FW_SIZE_MB: u32 = 96;

/// Device SRAM offset where `preboot` expects/relocates the boot FIT / U-Boot image (`gaudi2_fw_if.h`).
pub const UBOOT_FW_OFFSET: u64 = 0x10_0000; // 1 MiB -> 0x1000FFFF_FD100000
/// Device DRAM offset where Linux kernel is loaded (`gaudi2_fw_if.h`).
pub const LINUX_FW_OFFSET: u64 = 0x80_0000; // 8 MiB
/// `BOOT_FIT_SRAM_OFFSET` from `hl_boot_if.h`.
pub const BOOT_FIT_SRAM_OFFSET: u64 = 0x20_0000;

/// Management ARC & external FIT image 53-bit fabric `loadaddr`s observed in shipped 1.24.1 `gaudi2-boot-fit.itb` (Tier C/B).
pub const NIC_FW_LOAD_ADDR: u64 = 0x1000_FFFF_FDE0_0000;
pub const PID_ICCM_LOAD_ADDR: u64 = 0x1000_007F_F700_0000;
pub const PID_DCCM_LOAD_ADDR: u64 = 0x1000_007F_F702_0000;
pub const MGMT_ICCM_LOAD_ADDR: u64 = 0x1000_007F_F704_0000;
pub const MGMT_DCCM_LOAD_ADDR: u64 = 0x1000_007F_F706_0000;
pub const MGMT_HBM_SRAM_LOAD_ADDR: u64 = 0x1001_0000_01FA_4000;
pub const MGMT_HBM_RELOC_LOAD_ADDR: u64 = 0x1001_0000_01FB_4000;

// === Cortex-A53 40-bit Physical Address Space (Tier C: `boot-uboot.bin` & `gaudi2-fit.itb` `fdt-1`) ===
//
// Cortex-A53 has a 40-bit physical address space (`0x00_0000_0000 .. 0xFF_FFFF_FFFF`).
// While `preboot` FIT `loadaddr`s and host PCIe BARs address SoC apertures using 53-bit fabric
// addresses (`0x1000_...` / `0x1001_...`), code running ON the A53 cores accesses them at the
// 40-bit physical bases below.

/// A53-visible CFG/LBU MMIO base (`gaudi2-events@3ffc000000` `cfg_base`, 128 MiB).
pub const A53_CFG_BASE: u64 = 0x003F_F800_0000;
pub const A53_CFG_SIZE: u64 = 0x0800_0000; // 128 MiB
/// A53-visible Gaudi2 event controller base (`CFG + 0x0400_0000`).
pub const A53_EVENTS_BASE: u64 = 0x003F_FC00_0000;
/// A53-visible GIC-500 (`arm,gic-v3`) Distributor (`CFG + 0x0480_0000`, 128 KiB).
pub const A53_GICD_BASE: u64 = 0x003F_FC80_0000;
pub const A53_GICD_SIZE: u64 = 0x0002_0000;
/// A53-visible GIC-500 (`arm,gic-v3`) Redistributor (`CFG + 0x0484_0000`, 256 KiB).
pub const A53_GICR_BASE: u64 = 0x003F_FC84_0000;
pub const A53_GICR_SIZE: u64 = 0x0004_0000;
/// A53-visible PSOC UART0 (`arm,cmsdk-abp-uart` / `arm,mps2-uart`, SPI 0x102, 50 MHz).
pub const A53_UART0_BASE: u64 = 0x003F_FCC4_5000;
/// A53-visible VUART register (`vuart@3ffcc01110`, 8 B).
pub const A53_VUART_REG_BASE: u64 = 0x003F_FCC0_1110;
/// A53-visible Scratchpad SRAM (`sp_sram_base`, 20 KiB; mailboxes at `+0x1800`).
pub const A53_SP_SRAM_BASE: u64 = 0x003F_F7FE_0000;
pub const A53_SP_SRAM_SIZE: u64 = 0x5000;
/// A53-visible volatile boot info block (`boot_info_base`, 16 KiB).
pub const A53_BOOT_INFO_BASE: u64 = 0x003F_F7FE_5000;
pub const A53_BOOT_INFO_SIZE: u64 = 0x4000;
/// A53-visible STM trace port window (`stm_port_base`, 32 MiB).
pub const A53_STM_PORT_BASE: u64 = 0x007F_F400_0000;
pub const A53_STM_PORT_SIZE: u64 = 0x0200_0000;
/// A53-visible Device SRAM (`sram_base`, 48 MiB).
pub const A53_SRAM_BASE: u64 = 0x007F_FD00_0000;
pub const A53_SRAM_SIZE: u64 = 0x0300_0000;
/// A53 link/execution base for U-Boot and Mode B unikernel (`A53_SRAM_BASE + UBOOT_FW_OFFSET`).
pub const A53_UBOOT_LINK_BASE: u64 = A53_SRAM_BASE + UBOOT_FW_OFFSET; // 0x007F_FD10_0000
/// A53-visible HBM base (`memory@8000000000`).
pub const A53_HBM_BASE: u64 = 0x0080_0000_0000;
/// A53 Linux default memory window size (`0x5000000` = 80 MiB in `fdt-1`).
pub const A53_LINUX_MEM_SIZE: u64 = 0x0500_0000;
/// U-Boot HBM staging address for incoming `gaudi2-fit.itb` (`A53_HBM_BASE + LINUX_FW_OFFSET`).
pub const A53_LINUX_FIT_LOAD_ADDR: u64 = A53_HBM_BASE + LINUX_FW_OFFSET; // 0x0080_0080_0000
/// Stock `gaudi2-fit.itb` `/images/fdt-1` `load` address (`0x0080_0000_0000`).
pub const A53_LINUX_FDT_LOAD_ADDR: u64 = A53_HBM_BASE;
/// Stock `gaudi2-fit.itb` `/images/kernel-1` `load`/`entry` address (`0x0080_0208_0000`).
pub const A53_LINUX_KERNEL_LOAD_ADDR: u64 = 0x0080_0208_0000;

/// Reserved HBM carve-outs in stock `gaudi2-fit.itb` `fdt-1` (`no-map`; never overwrite from A53).
pub const A53_RSVD_ARCMGMT_RO: (u64, u64) = (0x0080_01FA_4000, 0x1_0000);
pub const A53_RSVD_ARCMGMT_RW: (u64, u64) = (0x0080_01FB_4000, 0x3_0000);
pub const A53_RSVD_RMA_VOL_0: (u64, u64) = (0x0080_01FE_4000, 0x5000);
pub const A53_RSVD_RMA_VOL_1: (u64, u64) = (0x0080_01FE_9000, 0x5000);
pub const A53_RSVD_RMA_VOL_2: (u64, u64) = (0x0080_01FE_E000, 0x1_0000);
pub const A53_RSVD_VUART0: (u64, u64) = (0x0080_01FF_E000, 0x1000);
pub const A53_RSVD_VUART1: (u64, u64) = (0x0080_01FF_F000, 0x1000);

// === ARCv2 32-bit Boot Memory Windows (`arcboot_rom.lds` / `soc.h`) ===

pub const ARC_BOOT_ICCM_BASE: u32 = 0x0000_0000;
pub const ARC_BOOT_ICCM_SIZE: u32 = 0x2_0000; // 128 KiB
pub const ARC_BOOT_SRAM_BASE: u32 = 0x1100_0000; // 48 MiB device SRAM alias
pub const ARC_BOOT_STM_BASE: u32 = 0x2400_0000; // 32 MiB
pub const ARC_BOOT_SPI_BASE: u32 = 0x2600_0000; // 16 MiB
pub const ARC_BOOT_SBROM_BASE: u32 = 0x27FC_0000; // 64 KiB
pub const ARC_BOOT_FWSRAM_BASE: u32 = 0x27FD_0000; // 64 KiB (ppboot)
pub const ARC_BOOT_SP_SRAM_BASE: u32 = 0x27FE_0000; // 64 KiB
pub const ARC_BOOT_CS_BASE: u32 = 0x2C00_0000; // 32 MiB
pub const ARC_BOOT_DCCM_BASE: u32 = 0x8000_0000; // 32 KiB
pub const ARC_BOOT_CFG_BASE: u32 = 0xF800_0000; // CFG space via HL_CFG_BASE

// === Address Space Helpers ===

/// Convert a CFG-relative offset (e.g., `mmPSOC_GLOBAL_CONF_CPU_BOOT_STATUS`) to 53-bit fabric PA.
#[inline]
pub const fn cfg_to_phys(cfg_offset: u32) -> u64 {
    CFG_BASE + (cfg_offset as u64)
}

/// Convert a CFG-relative offset to the 40-bit Cortex-A53 physical address (`0x3F_F800_0000 + off`).
#[inline]
pub const fn cfg_to_a53_phys(cfg_offset: u32) -> u64 {
    A53_CFG_BASE + (cfg_offset as u64)
}

/// Translate a 53-bit Gaudi2 SoC fabric address (`CFG`, `SP_SRAM`, `STM`, `SRAM`, or `HBM`
/// within the first 512 GiB) into the corresponding 40-bit Cortex-A53 physical address.
pub const fn fabric_to_a53_phys(addr64: u64) -> Result<u64, ProtoError> {
    if addr64 >= CFG_BASE && addr64 < CFG_BASE + A53_CFG_SIZE {
        Ok(A53_CFG_BASE + (addr64 - CFG_BASE))
    } else if addr64 >= SCRATCHPAD_SRAM_ADDR && addr64 < SCRATCHPAD_SRAM_ADDR + SCRATCHPAD_SRAM_SIZE {
        Ok(A53_SP_SRAM_BASE + (addr64 - SCRATCHPAD_SRAM_ADDR))
    } else if addr64 >= STM_FLASH_BASE_ADDR && addr64 < STM_FLASH_BASE_ADDR + STM_FLASH_SIZE {
        Ok(A53_STM_PORT_BASE + (addr64 - STM_FLASH_BASE_ADDR))
    } else if addr64 >= SRAM_BASE_ADDR && addr64 < SRAM_BASE_ADDR + SRAM_SIZE {
        Ok(A53_SRAM_BASE + (addr64 - SRAM_BASE_ADDR))
    } else if addr64 >= DRAM_PHYS_BASE && addr64 < DRAM_PHYS_BASE + 0x0080_0000_0000 {
        Ok(A53_HBM_BASE + (addr64 - DRAM_PHYS_BASE))
    } else {
        Err(ProtoError::OutOfRange)
    }
}

/// Convert a CFG-relative offset to the ARC boot window address (`0xF800_0000 + offset`).
#[inline]
pub const fn cfg_to_arc_boot(cfg_offset: u32) -> u32 {
    ARC_BOOT_CFG_BASE.wrapping_add(cfg_offset)
}

/// ARCboot ROM 64-bit load address to 32-bit ARC address translation (`common.c: check_load_addr_valid`).
///
/// Supports:
/// - MGMT/Boot ARC ICCM window (`0x1000_007F_F704_0000 .. +0x20000`) -> `0x0000_0000 + off`
/// - Scratchpad SRAM (`0x1000_007F_F7FE_0000 .. +0x10000`) -> `0x27FE_0000 + off`
/// - Device SRAM (`0x1000_FFFF_FD00_0000 .. +48 MiB`) -> `0x1100_0000 + off`
pub const fn soc64_to_arc32_boot(addr64: u64) -> Result<u32, ProtoError> {
    if addr64 >= MGMT_ICCM_LOAD_ADDR && addr64 < MGMT_ICCM_LOAD_ADDR + (ARC_BOOT_ICCM_SIZE as u64) {
        Ok((addr64 - MGMT_ICCM_LOAD_ADDR) as u32)
    } else if addr64 >= SCRATCHPAD_SRAM_ADDR && addr64 < SCRATCHPAD_SRAM_ADDR + SCRATCHPAD_SRAM_SIZE {
        Ok(ARC_BOOT_SP_SRAM_BASE + (addr64 - SCRATCHPAD_SRAM_ADDR) as u32)
    } else if addr64 >= SRAM_BASE_ADDR && addr64 < SRAM_BASE_ADDR + SRAM_SIZE {
        Ok(ARC_BOOT_SRAM_BASE + (addr64 - SRAM_BASE_ADDR) as u32)
    } else {
        Err(ProtoError::OutOfRange)
    }
}

/// Runtime QMAN/Scheduler ARC 256 MiB region IDs (`enum arc_regions_t` in `gaudi2_arc_common_packets.h`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArcRegion {
    Unused0 = 0,
    Sram = 1,
    Cfg = 2,
    General3 = 3,
    Hbm0Fw = 4,
    Hbm1GcData = 5,
    Hbm2GcData = 6,
    Hbm3GcData = 7,
    Dccm = 8,
    Pcie = 9,
    General10 = 10,
    General11 = 11,
    General12 = 12,
    General13 = 13,
    General14 = 14,
    Lbu = 15,
}

impl ArcRegion {
    /// Base address of a 256 MiB ARC region in its 32-bit virtual space (`region << 28`).
    #[inline]
    pub const fn base_addr(self) -> u32 {
        (self as u32) << 28
    }

    /// Combine a region index and 28-bit offset into a 32-bit ARC address.
    #[inline]
    pub const fn addr(self, offset_28bit: u32) -> Result<u32, ProtoError> {
        if offset_28bit >= (1 << 28) {
            Err(ProtoError::OutOfRange)
        } else {
            Ok(self.base_addr() | offset_28bit)
        }
    }
}

/// Compute offset inside a BAR0 aperture (`Address` relative to `STM_FLASH_BASE_ADDR`).
pub const fn phys_to_bar0_offset(addr64: u64) -> Option<u64> {
    if addr64 >= STM_FLASH_BASE_ADDR && addr64 < CFG_BASE + CFG_SIZE {
        Some(addr64 - STM_FLASH_BASE_ADDR)
    } else if addr64 >= BAR0_RSRVD_BASE_ADDR && addr64 < SRAM_BASE_ADDR + SRAM_SIZE {
        Some(CFG_REGION_SIZE + (addr64 - BAR0_RSRVD_BASE_ADDR))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_key_address_mappings() {
        assert_eq!(cfg_to_phys(0x04C4_B300), 0x1000_007F_FCC4_B300);
        assert_eq!(cfg_to_a53_phys(0x04C4_5000), A53_UART0_BASE);
        assert_eq!(cfg_to_a53_phys(0x0480_0000), A53_GICD_BASE);
        assert_eq!(cfg_to_a53_phys(0x0484_0000), A53_GICR_BASE);
        assert_eq!(
            fabric_to_a53_phys(SRAM_BASE_ADDR + UBOOT_FW_OFFSET),
            Ok(A53_UBOOT_LINK_BASE)
        );
        assert_eq!(fabric_to_a53_phys(CFG_BASE + 0x04C4_5000), Ok(A53_UART0_BASE));
        assert_eq!(fabric_to_a53_phys(SCRATCHPAD_SRAM_ADDR), Ok(A53_SP_SRAM_BASE));
        assert_eq!(
            fabric_to_a53_phys(MGMT_HBM_SRAM_LOAD_ADDR),
            Ok(A53_RSVD_ARCMGMT_RO.0)
        );
        assert_eq!(
            fabric_to_a53_phys(MGMT_HBM_RELOC_LOAD_ADDR),
            Ok(A53_RSVD_ARCMGMT_RW.0)
        );
        assert_eq!(soc64_to_arc32_boot(MGMT_ICCM_LOAD_ADDR), Ok(0));
        assert_eq!(soc64_to_arc32_boot(SRAM_BASE_ADDR + UBOOT_FW_OFFSET), Ok(0x1110_0000));
        assert_eq!(soc64_to_arc32_boot(SCRATCHPAD_SRAM_ADDR + 0x1800), Ok(0x27FE_1800));
        assert_eq!(ArcRegion::Hbm0Fw.base_addr(), 0x4000_0000);
        assert_eq!(ArcRegion::Dccm.base_addr(), 0x8000_0000);
        assert_eq!(ArcRegion::Lbu.addr(0x04C4_B300), Ok(0xF4C4_B300));
        assert_eq!(phys_to_bar0_offset(SRAM_BASE_ADDR), Some(0x0D00_0000));
    }
}
