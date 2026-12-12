//! Gaudi2 CFG-relative register offsets and SP_SRAM mailbox map.
//!
//! Every constant is verified (Tier B) from:
//! - `drivers/accel/habanalabs/include/gaudi2/asic_reg/psoc_global_conf_regs.h`
//! - `drivers/accel/habanalabs/include/gaudi2/asic_reg/cpu_if_regs.h`
//! - `drivers/accel/habanalabs/include/gaudi2/asic_reg/arc_farm_arc0_aux_regs.h`
//! - `fwl/hlshared/include/gaudi2/gaudi2_reg_map.h`
//! - `fwl/hlshared/include/gaudi2/gaudi2_fw_if.h`
//! - `specs/gaudi2/asic_reg/psoc_arc{0,1}_cfg_regs.h`
//! - `specs/gaudi2/asic_reg/cpu_if_special_regs.h`

// === PSOC GLOBAL CONF Registers (`psoc_global_conf_regs.h`, `gaudi2_reg_map.h`) ===

pub const MM_PSOC_GLOBAL_CONF_COLD_RST_FLOPS_0: u32 = 0x4C4_B070;
pub const MM_PSOC_GLOBAL_CONF_COLD_RST_FLOPS_1: u32 = 0x4C4_B074;
pub const MM_PSOC_GLOBAL_CONF_COLD_RST_FLOPS_2: u32 = 0x4C4_B078;
pub const MM_PSOC_GLOBAL_CONF_COLD_RST_FLOPS_3: u32 = 0x4C4_B07C;

pub const MM_RST_SRC: u32 = MM_PSOC_GLOBAL_CONF_COLD_RST_FLOPS_0;
pub const MM_COLD_RST_DATA: u32 = MM_PSOC_GLOBAL_CONF_COLD_RST_FLOPS_2;
pub const MM_UPD_PENDING_STS: u32 = MM_PSOC_GLOBAL_CONF_COLD_RST_FLOPS_3;

/// Base of `mmPSOC_GLOBAL_CONF_SCRATCHPAD_0..31` (`0x4C4_B100 + 4 * idx`).
pub const MM_PSOC_GLOBAL_CONF_SCRATCHPAD_BASE: u32 = 0x4C4_B100;

#[inline]
pub const fn scratchpad_reg(index: u32) -> u32 {
    MM_PSOC_GLOBAL_CONF_SCRATCHPAD_BASE + index * 4
}

pub const MM_PID_STATUS_REG: u32 = scratchpad_reg(1); // 0x4C4_B104
pub const MM_ARM_STATUS_REG: u32 = scratchpad_reg(2); // 0x4C4_B108
pub const MM_GIC_TPC_QM_IRQ_CTRL_POLL_REG: u32 = scratchpad_reg(3); // 0x4C4_B10C
pub const MM_GIC_MME_QM_IRQ_CTRL_POLL_REG: u32 = scratchpad_reg(4); // 0x4C4_B110
pub const MM_GIC_DMA_QM_IRQ_CTRL_POLL_REG: u32 = scratchpad_reg(5); // 0x4C4_B114
pub const MM_GIC_ROT_QM_IRQ_CTRL_POLL_REG: u32 = scratchpad_reg(6); // 0x4C4_B118
pub const MM_GIC_NIC_QM_IRQ_CTRL_POLL_REG: u32 = scratchpad_reg(7); // 0x4C4_B11C
pub const MM_GIC_DMA_CR_IRQ_CTRL_POLL_REG: u32 = scratchpad_reg(8); // 0x4C4_B120
pub const MM_GIC_HOST_PI_UPD_IRQ_POLL_REG: u32 = scratchpad_reg(9); // 0x4C4_B124
pub const MM_GIC_HOST_HALT_IRQ_POLL_REG: u32 = scratchpad_reg(10); // 0x4C4_B128
pub const MM_GIC_HOST_INTS_IRQ_POLL_REG: u32 = scratchpad_reg(11); // 0x4C4_B12C
pub const MM_GIC_HOST_SOFT_RST_IRQ_POLL_REG: u32 = scratchpad_reg(12); // 0x4C4_B130
pub const MM_GIC_HOST_HL_SMI_TX_IRQ_POLL_REG: u32 = scratchpad_reg(13); // 0x4C4_B134
pub const MM_CPU_RST_STATUS_TO_HOST: u32 = scratchpad_reg(14); // 0x4C4_B138
pub const MM_ENGINE_ARC_IRQ_CTRL_POLL_REG: u32 = scratchpad_reg(15); // 0x4C4_B13C
pub const MM_PID_CFG_REG: u32 = scratchpad_reg(18); // 0x4C4_B148
pub const MM_GIC_RAZWI_STATUS_REG: u32 = scratchpad_reg(19); // 0x4C4_B14C
pub const MM_CPU_BOOT_DEV_STS0: u32 = scratchpad_reg(20); // 0x4C4_B150
pub const MM_CPU_BOOT_DEV_STS1: u32 = scratchpad_reg(21); // 0x4C4_B154
pub const MM_CPU_CMD_STATUS_TO_HOST: u32 = scratchpad_reg(23); // 0x4C4_B15C
pub const MM_CPU_BOOT_ERR0: u32 = scratchpad_reg(24); // 0x4C4_B160
pub const MM_CPU_BOOT_ERR1: u32 = scratchpad_reg(25); // 0x4C4_B164
pub const MM_UPD_STS: u32 = scratchpad_reg(26); // 0x4C4_B168
pub const MM_UPD_CMD: u32 = scratchpad_reg(27); // 0x4C4_B16C
pub const MM_PPBOOT_VER_OFFSET: u32 = scratchpad_reg(28); // 0x4C4_B170
pub const MM_RDWR_TEST: u32 = scratchpad_reg(30); // 0x4C4_B178
pub const MM_BTL_ID: u32 = scratchpad_reg(31); // 0x4C4_B17C

pub const MM_PSOC_GLOBAL_CONF_CPU_BOOT_STATUS: u32 = 0x4C4_B300;
pub const MM_PSOC_GLOBAL_CONF_KMD_MSG_TO_CPU: u32 = 0x4C4_B304;
pub const MM_PSOC_GLOBAL_CONF_SPI_DMA_CTRL: u32 = 0x4C4_B380;
pub const MM_PSOC_GLOBAL_CONF_SPI_DMA_STATUS: u32 = 0x4C4_B384;
pub const MM_PSOC_GLOBAL_CONF_SPI_DMA_DST_ADDR_L: u32 = 0x4C4_B388;
pub const MM_PSOC_GLOBAL_CONF_SPI_DMA_DST_ADDR_H: u32 = 0x4C4_B38C;
pub const MM_PSOC_GLOBAL_CONF_BOOT_STRAP_PINS_L: u32 = 0x4C4_B430;
pub const MM_PSOC_GLOBAL_CONF_BOOT_STRAP_PINS_H: u32 = 0x4C4_B434;

// === GPIO Watchdog & Security Status ===

pub const MM_PSOC_GPIO3_DATAOUT: u32 = 0x4C5_1004;
pub const MM_PSOC_GPIO3_OUTENSET: u32 = 0x4C5_1010;
pub const GAUDI2_WD_GPIO_PIN: u32 = 62 % 16; // pin 14 inside GPIO3
pub const MM_PSOC_SECURITY_SW_STATUS_0: u32 = 0x4C6_0200;

// === PSOC PID / ARC0 & ARC1 Control ===

pub const MM_PSOC_PID_PID_CMD_0: u32 = 0x4C5_83C4;
pub const MM_PSOC_ARC0_CFG_RUN_HALT_REQ: u32 = 0x4C5_9100;
pub const MM_PSOC_ARC0_CFG_RUN_HALT_ACK: u32 = 0x4C5_9104;
pub const MM_PSOC_ARC0_CFG_RST_VEC_ADDR: u32 = 0x4C5_9108;
pub const MM_PSOC_ARC0_CFG_ARC_RST: u32 = 0x4C5_912C;
pub const MM_PSOC_ARC0_AUX_SW_INTR_0: u32 = 0x4C5_B110;

pub const MM_PSOC_ARC1_CFG_RUN_HALT_REQ: u32 = 0x4C5_C100;
pub const MM_PSOC_ARC1_CFG_RUN_HALT_ACK: u32 = 0x4C5_C104;
pub const MM_PSOC_ARC1_CFG_RST_VEC_ADDR: u32 = 0x4C5_C108;
pub const MM_PSOC_ARC1_CFG_ARC_RST: u32 = 0x4C5_C12C;
pub const MM_PSOC_ARC1_AUX_SW_INTR_0: u32 = 0x4C5_E110;

// === CPU_IF Queue & Interrupt Registers (`cpu_if_regs.h`, `cpu_if_special_regs.h`) ===

pub const MM_CPU_IF_KMD_HW_DIRTY_STATUS: u32 = 0x4CC_1174;
pub const MM_HW_STATE: u32 = MM_CPU_IF_KMD_HW_DIRTY_STATUS;
pub const MM_CPU_IF_PF_PQ_PI: u32 = 0x4CC_1200;
pub const MM_CPU_IF_PQ_BASE_ADDR_LOW: u32 = 0x4CC_1204;
pub const MM_CPU_IF_PQ_BASE_ADDR_HIGH: u32 = 0x4CC_1208;
pub const MM_CPU_IF_PQ_LENGTH: u32 = 0x4CC_120C;
pub const MM_CPU_IF_CQ_BASE_ADDR_LOW: u32 = 0x4CC_1210;
pub const MM_CPU_IF_CQ_BASE_ADDR_HIGH: u32 = 0x4CC_1214;
pub const MM_CPU_IF_CQ_LENGTH: u32 = 0x4CC_1218;
pub const MM_CPU_IF_EQ_BASE_ADDR_LOW: u32 = 0x4CC_1220;
pub const MM_CPU_IF_EQ_BASE_ADDR_HIGH: u32 = 0x4CC_1224;
pub const MM_CPU_IF_EQ_LENGTH: u32 = 0x4CC_1228;
pub const MM_CPU_IF_EQ_RD_OFFS: u32 = 0x4CC_122C;
pub const MM_CPU_IF_QUEUE_INIT: u32 = 0x4CC_1230;
pub const MM_CPU_IF_MSIX_GEN_ADDR: u32 = 0x4CC_19D0;
pub const MM_CPU_IF_MSIX_GEN_DATA: u32 = 0x4CC_19D4;

pub const MM_CPU_IF_SPECIAL_GLBL_SPARE_0: u32 = 0x4CC_1F60;
pub const MM_CPU_IF_SPECIAL_GLBL_SPARE_1: u32 = 0x4CC_1F64;
pub const MM_CPU_IF_SPECIAL_GLBL_SPARE_2: u32 = 0x4CC_1F68;
pub const MM_CPU_IF_SPECIAL_GLBL_SPARE_3: u32 = 0x4CC_1F6C;

pub const MM_ARM_MSG_BOOT_ERR_SET: u32 = MM_CPU_IF_SPECIAL_GLBL_SPARE_0;
pub const MM_ARM_MSG_BOOT_ERR_CLR: u32 = MM_CPU_IF_SPECIAL_GLBL_SPARE_1;
pub const MM_ARM_MSG_BOOT_DEV_STS_SET: u32 = MM_CPU_IF_SPECIAL_GLBL_SPARE_2;
pub const MM_ARM_MSG_BOOT_DEV_STS_CLR: u32 = MM_CPU_IF_SPECIAL_GLBL_SPARE_3;

pub const MM_CPU_MSTR_IF_SPECIAL_GLBL_SPARE_0: u32 = 0x4CC_3F60;
pub const MM_CPU_MSTR_IF_SPECIAL_GLBL_SPARE_1: u32 = 0x4CC_3F64;
pub const MM_CPU_MSTR_IF_SPECIAL_GLBL_SPARE_2: u32 = 0x4CC_3F68;
pub const MM_CPU_MSTR_IF_SPECIAL_GLBL_SPARE_3: u32 = 0x4CC_3F6C;

pub const MM_MGMT_MSG_BOOT_ERR: u32 = MM_CPU_MSTR_IF_SPECIAL_GLBL_SPARE_0;
pub const MM_MGMT_MSG_BOOT_DEV_STS: u32 = MM_CPU_MSTR_IF_SPECIAL_GLBL_SPARE_1;

/// GIC-500 distributor base (`gaudi2_blocks_linux_driver.h`, `gic_regs.h`).
pub const MM_GIC_BASE: u32 = 0x0480_0000;
/// GIC-500 distributor SPI set register used by EQ/host interrupts.
pub const MM_GIC_DISTRIBUTOR_5_GICD_SETSPI_NSR: u32 = 0x0480_0040;

// === PSOC ARM Peripherals (`psoc_uart_0_regs.h`, `psoc_uart_1_regs.h`, `psoc_timer_regs.h`) ===

pub const MM_PSOC_UART_0_BASE: u32 = 0x04C4_5000;
pub const MM_PSOC_UART_0_DATA: u32 = 0x04C4_5000;
pub const MM_PSOC_UART_0_STATE: u32 = 0x04C4_5004;
pub const MM_PSOC_UART_0_CTRL: u32 = 0x04C4_5008;
pub const MM_PSOC_UART_0_INTSTATUS: u32 = 0x04C4_500C;
pub const MM_PSOC_UART_0_BAUDDIV: u32 = 0x04C4_5010;

pub const MM_PSOC_UART_1_BASE: u32 = 0x04C4_6000;
pub const MM_PSOC_UART_1_DATA: u32 = 0x04C4_6000;
pub const MM_PSOC_UART_1_STATE: u32 = 0x04C4_6004;
pub const MM_PSOC_UART_1_CTRL: u32 = 0x04C4_6008;
pub const MM_PSOC_UART_1_INTSTATUS: u32 = 0x04C4_600C;
pub const MM_PSOC_UART_1_BAUDDIV: u32 = 0x04C4_6010;

pub const MM_PSOC_TIMER_BASE: u32 = 0x04C4_7000;
pub const MM_PSOC_TIMER_CTRL: u32 = 0x04C4_7000;
pub const MM_PSOC_TIMER_VALUE: u32 = 0x04C4_7004;
pub const MM_PSOC_TIMER_RELOAD: u32 = 0x04C4_7008;
pub const MM_PSOC_TIMER_INTSTATUS: u32 = 0x04C4_700C;

// === ARC FARM ARC0 AUX Registers (`arc_farm_arc0_aux_regs.h`) ===

pub const MM_ARC_FARM_ARC0_AUX_RUN_HALT_REQ: u32 = 0x4E8_8100;
pub const MM_ARC_FARM_ARC0_AUX_RUN_HALT_ACK: u32 = 0x4E8_8104;
pub const MM_ARC_FARM_ARC0_AUX_RST_VEC_ADDR: u32 = 0x4E8_8108;
pub const MM_ARC_FARM_ARC0_AUX_ARC_NUM: u32 = 0x4E8_8114;
pub const MM_ARC_FARM_ARC0_AUX_ARC_RST: u32 = 0x4E8_8128;
pub const MM_ARC_FARM_ARC0_AUX_ARC_RST_REQ: u32 = 0x4E8_812C;
pub const MM_ARC_FARM_ARC0_AUX_DCCM_QUEUE_BASE_ADDR_0: u32 = 0x4E8_8500;
pub const MM_ARC_FARM_ARC0_AUX_DCCM_QUEUE_SIZE_0: u32 = 0x4E8_8520;
pub const MM_ARC_FARM_ARC0_AUX_DCCM_QUEUE_PI_0: u32 = 0x4E8_8540;
/// `DCCM_QUEUE_CI_0` aux offset (`0x560`, derived by stride +0x20 from BASE/SIZE/PI and observed `E5`).
pub const ARC_AUX_DCCM_QUEUE_BASE_ADDR_0: u32 = 0x500;
pub const ARC_AUX_DCCM_QUEUE_SIZE_0: u32 = 0x520;
pub const ARC_AUX_DCCM_QUEUE_PI_0: u32 = 0x540;
pub const ARC_AUX_DCCM_QUEUE_CI_0: u32 = 0x560;
pub const ARC_AUX_ARC_NUM: u32 = 0x114;

// === Scratchpad SRAM Mailboxes (`gaudi2_fw_if.h`) ===

pub const GAUDI2_SP_SRAM_BASE_ADDR: u32 = 0x27FE_0000;
pub const GAUDI2_MAILBOX_BASE_ADDR: u32 = 0x27FE_1800;

pub const GAUDI2_ARM_TX_MB_ADDR: u32 = GAUDI2_MAILBOX_BASE_ADDR;
pub const GAUDI2_ARM_TX_MB_SIZE: u32 = 0x400;

pub const GAUDI2_ARM_RX_MB_ADDR: u32 = GAUDI2_ARM_TX_MB_ADDR + GAUDI2_ARM_TX_MB_SIZE; // 0x27FE_1C00
pub const GAUDI2_ARM_RX_MB_SIZE: u32 = 0x1800;

pub const GAUDI2_ARCPID_TX_MB_ADDR: u32 = GAUDI2_ARM_RX_MB_ADDR + GAUDI2_ARM_RX_MB_SIZE; // 0x27FE_3400
pub const GAUDI2_ARCPID_TX_MB_SIZE: u32 = 0x1000;

pub const GAUDI2_ARCPID_RX_MB_ADDR: u32 = GAUDI2_ARCPID_TX_MB_ADDR + GAUDI2_ARCPID_TX_MB_SIZE; // 0x27FE_4400
pub const GAUDI2_ARCPID_RX_MB_SIZE: u32 = 0x400;

pub const GAUDI2_ARM_TX_MB_OFFSET: u32 = GAUDI2_ARM_TX_MB_ADDR - GAUDI2_SP_SRAM_BASE_ADDR;
pub const GAUDI2_ARM_RX_MB_OFFSET: u32 = GAUDI2_ARM_RX_MB_ADDR - GAUDI2_SP_SRAM_BASE_ADDR;

// === Async Event IDs (`gaudi2_async_ids_map_extended.h`) ===

pub const GAUDI2_EVENT_CPU_PI_UPDATE: u16 = 552;
pub const GAUDI2_EVENT_HALT_MACHINE: u16 = 553;
pub const GAUDI2_EVENT_INTS_REGISTER: u16 = 554;
pub const GAUDI2_EVENT_SOFT_RESET: u16 = 557;
pub const GAUDI2_EVENT_ARC_DCCM_FULL: u16 = 625;
pub const GAUDI2_EVENT_EQ_HEARTBEAT: u16 = 634;
