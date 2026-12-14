// SPDX-License-Identifier: MIT OR Apache-2.0
//! `#![no_std]` Loss-free completion and IRQ/error classification for Gaudi 2 DEC.
//!
//! Matches `drivers/accel/habanalabs/common/decoder.c`, `gaudi2/gaudi2.c:1117-1143`,
//! `gaudi2/gaudi2.c:9684-9719`, and `upstream vcmd.c`.

use crate::dec::vcmd;
use crate::dec::vsi;

pub const BRDG_CAUSE_COUNT: usize = 25;
pub const BRDG_CAUSE_MASK: u32 = 0x01FF_FFFF;

// Notifier event bitmasks (`include/uapi/drm/habanalabs_accel.h:1169-1179`).
pub const NOTIFIER_UNDEFINED_OPCODE: u64 = 1 << 1;
pub const NOTIFIER_DEVICE_RESET: u64 = 1 << 2;
pub const NOTIFIER_USER_ENGINE_ERR: u64 = 1 << 5;
pub const NOTIFIER_GENERAL_HW_ERR: u64 = 1 << 6;
pub const NOTIFIER_RAZWI: u64 = 1 << 7;
pub const NOTIFIER_PAGE_FAULT: u64 = 1 << 8;

/// All 25 `VDEC_BRDG_CTRL_CAUSE_INTR` bit names (`gaudi2.c:1117-1143`).
pub const BRDG_ERROR_CAUSES: [&str; BRDG_CAUSE_COUNT] = [
    "msix_vcd_hbw_sei",
    "msix_l2c_hbw_sei",
    "msix_nrm_hbw_sei",
    "msix_abnrm_hbw_sei",
    "msix_vcd_lbw_sei",
    "msix_l2c_lbw_sei",
    "msix_nrm_lbw_sei",
    "msix_abnrm_lbw_sei",
    "apb_vcd_lbw_sei",
    "apb_l2c_lbw_sei",
    "apb_nrm_lbw_sei",
    "apb_abnrm_lbw_sei",
    "dec_sei",
    "dec_apb_sei",
    "trc_apb_sei",
    "lbw_mstr_if_sei",
    "axi_split_bresp_err_sei",
    "hbw_axi_wr_viol_sei",
    "hbw_axi_rd_viol_sei",
    "lbw_axi_wr_viol_sei",
    "lbw_axi_rd_viol_sei",
    "vcd_spi",
    "l2c_spi",
    "nrm_spi",
    "abnrm_spi",
];

/// VCMD `SWREG15[2:0]` work states (`gaudi2.c:115-119`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum WorkState {
    Idle = 0,
    Work = 1,
    Stall = 2,
    Pend = 3,
    Abort = 4,
    Unknown(u32),
}

impl WorkState {
    #[must_use]
    pub const fn from_swreg15(swreg15: u32) -> Self {
        match swreg15 & 0x7 {
            0 => Self::Idle,
            1 => Self::Work,
            2 => Self::Stall,
            3 => Self::Pend,
            4 => Self::Abort,
            other => Self::Unknown(other),
        }
    }

    /// Matches `IS_DEC_IDLE(dec_swreg15)` (`gaudi2.c:117-119`).
    #[must_use]
    pub const fn is_idle(self) -> bool {
        matches!(self, Self::Idle | Self::Pend)
    }

    #[must_use]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::Idle => 0,
            Self::Work => 1,
            Self::Stall => 2,
            Self::Pend => 3,
            Self::Abort => 4,
            Self::Unknown(v) => v,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Severity {
    Ok = 0,
    ResetDone = 1,
    RecoverableErr = 2,
    DeviceResetRequired = 3,
}

/// Cross-wire IRQ classification matching `struct g2cf_dec_irq_classification`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IrqClassification {
    pub vcmd_irq_status: u32,
    pub vcmd_work_state: u32,
    pub vsi_irq_status: u32,
    pub brdg_cause_intr: u32,
    pub severity: u32,
    pub reset_required: u32,
    pub abnormal_mask: u32,
    pub unknown_bits: u32,
    pub notifier_events: u64,
}

impl IrqClassification {
    #[must_use]
    pub const fn classify(
        vcmd_irq_status: u32,
        vcmd_work_state: u32,
        vsi_irq_status: u32,
        brdg_cause_intr: u32,
    ) -> Self {
        let mut notifier = 0u64;
        let abnormal = vcmd_irq_status & vcmd::IRQ_ABNORMAL_MASK;
        let unknown =
            (vcmd_irq_status & !vcmd::IRQ_VALID_MASK) | (brdg_cause_intr & !BRDG_CAUSE_MASK);
        let mut reset_req = 0u32;

        if (vcmd_irq_status & vcmd::IRQ_TIMEOUT) != 0 {
            reset_req = 1;
            notifier |= NOTIFIER_GENERAL_HW_ERR | NOTIFIER_DEVICE_RESET;
        }
        if (vcmd_irq_status & vcmd::IRQ_CMDERR) != 0 {
            notifier |= NOTIFIER_UNDEFINED_OPCODE;
        }
        if (vcmd_irq_status & (vcmd::IRQ_ENDCMD | vcmd::IRQ_BUSERR | vcmd::IRQ_ABORT)) != 0 {
            notifier |= NOTIFIER_USER_ENGINE_ERR;
        }

        if (vsi_irq_status & (vsi::IRQ_TIMEOUT | vsi::IRQ_EXT_TIMEOUT_INT)) != 0 {
            reset_req = 1;
            notifier |= NOTIFIER_GENERAL_HW_ERR | NOTIFIER_DEVICE_RESET;
        }
        if (vsi_irq_status
            & (vsi::IRQ_BUS_INT
                | vsi::IRQ_ERROR_INT
                | vsi::IRQ_ABORT_INT
                | vsi::IRQ_BUFFER_INT
                | vsi::IRQ_STRM_CORRUPTED))
            != 0
        {
            notifier |= NOTIFIER_USER_ENGINE_ERR;
        }

        if (brdg_cause_intr & 0x001F_FFFF) != 0 {
            notifier |= NOTIFIER_GENERAL_HW_ERR;
            if (brdg_cause_intr & 0x001E_0000) != 0 {
                notifier |= NOTIFIER_RAZWI;
            }
        }

        let severity = if reset_req != 0 {
            Severity::DeviceResetRequired as u32
        } else if abnormal != 0 || unknown != 0 || notifier != 0 {
            Severity::RecoverableErr as u32
        } else if (vcmd_irq_status & vcmd::IRQ_RESET) != 0 && (vcmd_irq_status & vcmd::IRQ_JMP) == 0
        {
            Severity::ResetDone as u32
        } else {
            Severity::Ok as u32
        };

        Self {
            vcmd_irq_status,
            vcmd_work_state: vcmd_work_state & 0x7,
            vsi_irq_status,
            brdg_cause_intr,
            severity,
            reset_required: reset_req,
            abnormal_mask: abnormal,
            unknown_bits: unknown,
            notifier_events: notifier,
        }
    }

    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.severity == Severity::Ok as u32 && self.unknown_bits == 0
    }
}

/// Cross-wire completion report matching `struct g2cf_dec_completion_report`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompletionReport {
    pub magic: u32,
    pub abi: u32,
    pub core_id: u32,
    pub expected_cb_id: u32,
    pub observed_cb_id: u32,
    pub exe_cmdbuf_count: u32,
    pub rdy_cmdbuf_count: u32,
    pub work_state: u32,
    pub vcmd_irq_status: u32,
    pub vsi_irq_status: u32,
    pub strm_end_offset: u32,
    pub fault_code: u32,
    pub notifier_events: u64,
    pub reserved: [u32; 2],
}
