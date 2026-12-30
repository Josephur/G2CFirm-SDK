//! Stage 5 MME Engine ARC indirect descriptor patching ABI (V1 and V2).
//!
//! The frozen `G2CF_MME_INDIRECT_V1` control block remains at ABI 1. Check
//! [`validate_v2_pair`] before publishing a `G2CF_MME_INDIRECT_V2` configuration.
//!
//! Hardware target: Intel Gaudi 2 HL-225 (SynapseAI 1.24.2 SCAL container format).

use core::fmt;
use core::mem::{offset_of, size_of};

use crate::{ProtoError, read_u32_le, read_u64_le, write_u32_le, write_u64_le};

mod compact;
pub mod profile;
pub mod report;
mod v2;
pub use compact::*;
pub use v2::*;

// ---------------------------------------------------------------------------
// Core Control Block Location, Identification & Hardware Constants
// ---------------------------------------------------------------------------

/// Byte offset of [`G2cfMmeCtrlV1`] inside the MME Engine ARC 32 KiB DCCM.
pub const G2CF_MME_CTRL_DCCM_OFF: u32 = 0x2400;

/// ARC CPU address of [`G2cfMmeCtrlV1`] (`ARC_REGION8_DCCM + G2CF_MME_CTRL_DCCM_OFF`).
pub const G2CF_MME_CTRL_ARC_ADDR: u32 = 0x8000_2400;

/// Control block magic value (`"G2M1"` in little-endian).
pub const G2CF_MME_MAGIC: u32 = 0x314D_3247;

/// ABI version for `G2CF_MME_INDIRECT_V1`.
pub const G2CF_MME_ABI_VERSION: u32 = 1;

/// Exact encoded byte size of [`G2cfMmeCtrlV1`].
pub const G2CF_MME_CTRL_SIZE: usize = 128;

/// Exact encoded byte size of [`G2cfMmeEntryV1`].
pub const G2CF_MME_ENTRY_SIZE: usize = 32;

/// Valid MME compute engine `ARC_NUM` for `DCORE0_MME_0` (`engine_index = 0`).
pub const G2CF_MME_ARC_NUM_ENG0: u32 = 31;

/// Valid MME compute engine `ARC_NUM` for `DCORE2_MME_0` (`engine_index = 1`).
pub const G2CF_MME_ARC_NUM_ENG1: u32 = 32;

// ---------------------------------------------------------------------------
// User HBM Window & Indirection Table Limits
// ---------------------------------------------------------------------------

/// High-32 mask applied to validate Gaudi 2 user HBM virtual addresses.
pub const G2CF_HBM_VA_PREFIX_MASK: u32 = 0xFFFF_FF00;

/// Expected masked high-32 prefix for Gaudi 2 user HBM virtual addresses.
pub const G2CF_HBM_VA_PREFIX_VAL: u32 = 0x1001_6000;

/// Size of one ARC HBM address extension window (`ARC_REGION6_HBM2`, 256 MiB).
pub const G2CF_HBM_WINDOW_SIZE: u32 = 0x1000_0000;

/// Low-28 offset mask within a 256 MiB ARC HBM window.
pub const G2CF_HBM_WINDOW_MASK: u32 = 0x0FFF_FFFF;

/// Required byte alignment of the HBM indirection table base address.
pub const G2CF_MME_TABLE_ALIGN: u64 = 32;

/// Minimum allowed number of entries in an HBM indirection table.
pub const G2CF_MME_TABLE_MIN_ENTRIES: u32 = 1;

/// Maximum allowed number of entries in an HBM indirection table.
pub const G2CF_MME_TABLE_MAX_ENTRIES: u32 = 65_536;

/// Maximum allowed number of `u16` entries in a router index array.
pub const G2CF_MME_ROUTER_MAX_ENTRIES: u32 = 65_536;

/// Router array sentinel indicating an inactive expert (triggers `NULL_DESC` skip).
pub const G2CF_MME_ROUTER_SKIP_SENTINEL: u16 = 0xFFFF;

// ---------------------------------------------------------------------------
// DCORE0..3 Sync Manager SOB LBU Ranges
// ---------------------------------------------------------------------------

/// ARC LBU base address of `DCORE0` Sync Manager `SOB_OBJ_0..8191`.
pub const DCORE0_SM_SOB_LBU_BASE: u32 = 0xF410_0000;
/// ARC LBU inclusive end address of `DCORE0` Sync Manager `SOB_OBJ_8191`.
pub const DCORE0_SM_SOB_LBU_END: u32 = 0xF410_7FFC;

/// ARC LBU base address of `DCORE1` Sync Manager `SOB_OBJ_0..8191`.
pub const DCORE1_SM_SOB_LBU_BASE: u32 = 0xF430_0000;
/// ARC LBU inclusive end address of `DCORE1` Sync Manager `SOB_OBJ_8191`.
pub const DCORE1_SM_SOB_LBU_END: u32 = 0xF430_7FFC;

/// ARC LBU base address of `DCORE2` Sync Manager `SOB_OBJ_0..8191`.
pub const DCORE2_SM_SOB_LBU_BASE: u32 = 0xF450_0000;
/// ARC LBU inclusive end address of `DCORE2` Sync Manager `SOB_OBJ_8191`.
pub const DCORE2_SM_SOB_LBU_END: u32 = 0xF450_7FFC;

/// ARC LBU base address of `DCORE3` Sync Manager `SOB_OBJ_0..8191`.
pub const DCORE3_SM_SOB_LBU_BASE: u32 = 0xF470_0000;
/// ARC LBU inclusive end address of `DCORE3` Sync Manager `SOB_OBJ_8191`.
pub const DCORE3_SM_SOB_LBU_END: u32 = 0xF470_7FFC;

/// Number of SOB objects per DCORE Sync Manager.
pub const SM_SOB_COUNT_PER_DCORE: u32 = 8192;

// ---------------------------------------------------------------------------
// Capability Bitmask
// ---------------------------------------------------------------------------

/// Full stock SynapseAI 1.24.2 Queue 0 + ECB + `SCHED_DMA_V2` pass-through parity.
pub const CAP_PASSTHROUGH: u32 = 1 << 0;
/// Invocation-indexed HBM indirection table via `ARC_REGION6_HBM2`.
pub const CAP_INDIRECT_V1: u32 = 1 << 1;
/// Hardware `MME_CTRL_LO_CMD.NULL_DESC` conditional skip preserving completion SOBs.
pub const CAP_COND_SKIP: u32 = 1 << 2;
/// Per-entry `FP8_BIAS` (`0xB298`) QMAN `WREG_32` patching.
pub const CAP_FP8_BIAS: u32 = 1 << 3;
/// Two-level routed lookup (`router_u16[wd_seq] -> table[expert]`).
pub const CAP_ROUTER_IDX: u32 = 1 << 4;
/// On-device Sync Manager SOB wait synchronizing upstream TPC router completion.
pub const CAP_ROUTER_SYNC: u32 = 1 << 5;
/// Wait for each routed activation's own virtual TPC SOB.
pub const CAP_WAIT_VIRT_TPC_SOB: u32 = 1 << 6;
/// Variable-height expert buckets and standalone FP8 bias patches.
pub const CAP_INDIRECT_V2: u32 = 1 << 7;

/// Immutable run table and per-descriptor expert and height words in Mode 3.
pub const CAP_COMPACT_BUCKETS: u32 = 1 << 8;
/// Optional device SRAM weight banks for Compact Mode 3 only.
pub const CAP_COMPACT_SRAM_B: u32 = 1 << 11;
/// Optional physical row pitches and FP8 transposed B for Compact Mode 3.
pub const CAP_COMPACT_PITCHES: u32 = 1 << 12;
/// One completion for the empty slots at the end of a Compact list. Requires
/// [`CTRL_FLAG_COMPACT_EARLY_END`].
pub const CAP_COMPACT_EARLY_END: u32 = 1 << 13;
/// Pitched Compact runs accept up to 128 rows instead of 64.
pub const CAP_COMPACT_ROWS_128: u32 = 1 << 14;
/// Required by the original V2 layout, including images without compact runs.
pub const CAP_V2: u32 = CAP_PASSTHROUGH
    | CAP_INDIRECT_V1
    | CAP_COND_SKIP
    | CAP_FP8_BIAS
    | CAP_ROUTER_IDX
    | CAP_ROUTER_SYNC
    | CAP_WAIT_VIRT_TPC_SOB
    | CAP_INDIRECT_V2;
/// Capabilities of the default Compact image. Optional images add extra bits.
pub const CAP_ALL: u32 = CAP_V2 | CAP_COMPACT_BUCKETS;

// ---------------------------------------------------------------------------
// Operating Modes
// ---------------------------------------------------------------------------

/// Default boot mode: 100% stock 1.24.2 pass-through behavior.
pub const MODE_PASSTHROUGH: u32 = 0;
/// Direct invocation-indexed lookup: `table[wd_seq % table_entries]`.
pub const MODE_INDEXED: u32 = 1;
/// Two-level routed lookup: `expert = router_u16[wd_seq]; table[expert]` (or skip if `0xFFFF`).
pub const MODE_ROUTED: u32 = 2;
/// V2 slot lookup followed by a per-expert A/B/C table lookup.
pub const MODE_BUCKET_V2: u32 = 3;

// ---------------------------------------------------------------------------
// Control Flags
// ---------------------------------------------------------------------------

/// Reset `wd_seq` to 0 on `ENG_COMPUTE_ARC_CMD_ALLOC_BARRIER`.
pub const CTRL_FLAG_RESET_ON_ALLOC_BARRIER: u32 = 1 << 0;
/// Reset `wd_seq` to 0 on `ENG_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3`.
pub const CTRL_FLAG_RESET_ON_DISPATCH_ECB: u32 = 1 << 1;
/// Invalidate ARC D-cache line (`dc_ivdl`) before reading each HBM table/router entry.
pub const CTRL_FLAG_INV_DCACHE_PER_ENTRY: u32 = 1 << 2;
/// Enable Sync Manager SOB polling on `sync_sob_lbu_addr` before router/table reads.
pub const CTRL_FLAG_ROUTER_SYNC_SOB: u32 = 1 << 3;
/// Read routed data after the current work descriptor's virtual TPC dependency.
pub const CTRL_FLAG_WAIT_VIRT_TPC_SOB: u32 = 1 << 4;
/// Select compact run and slot layouts after checking [`validate_compact_pair`].
pub const CTRL_FLAG_COMPACT_BUCKETS: u32 = 1 << 8;
/// Complete the remaining work descriptors of a Compact list with one packet
/// once every later route word is zero. The host promises that all words of a
/// list are final before its first empty slot is read. Requires
/// [`CTRL_FLAG_COMPACT_BUCKETS`] and [`CAP_COMPACT_EARLY_END`] on both ARCs.
/// Counters and completion objects end as they do without the flag.
pub const CTRL_FLAG_COMPACT_EARLY_END: u32 = 1 << 9;

/// Mask of all defined [`G2cfMmeCtrlV1::flags`] bits.
pub const CTRL_FLAGS_KNOWN_MASK: u32 = CTRL_FLAG_RESET_ON_ALLOC_BARRIER
    | CTRL_FLAG_RESET_ON_DISPATCH_ECB
    | CTRL_FLAG_INV_DCACHE_PER_ENTRY
    | CTRL_FLAG_ROUTER_SYNC_SOB
    | CTRL_FLAG_WAIT_VIRT_TPC_SOB
    | CTRL_FLAG_COMPACT_BUCKETS
    | CTRL_FLAG_COMPACT_EARLY_END;

// ---------------------------------------------------------------------------
// Firmware State & Fault Codes
// ---------------------------------------------------------------------------

/// Firmware is initializing (pre-canary barrier or before publishing `G2M1`).
pub const STATE_BOOT: u32 = 0;
/// Firmware is live in the main Queue 0 / ECB dispatch loop.
pub const STATE_RUN: u32 = 1;
/// Firmware encountered an unrecoverable CPU exception or fatal boot check failure.
pub const STATE_FAULT: u32 = 0xFA17;

/// No fault.
pub const FAULT_NONE: u32 = 0;
/// `ARC_AUX_ARC_NUM` is neither 31 (`DCORE0_MME_0`) nor 32 (`DCORE2_MME_0`).
pub const FAULT_BAD_ARC_NUM: u32 = 1;
/// SCAL boot handshake fence address in `SCRATCHPAD_0` failed validation.
pub const FAULT_BAD_HS_ADDR: u32 = 2;
/// HBM VA high-32 failed `(hi & 0xFFFF_FF00) == 0x1001_6000`.
pub const FAULT_BAD_HBM_PREFIX: u32 = 3;
/// Table/router count, alignment, range, or 256 MiB window bounds check failed.
pub const FAULT_TABLE_OOB: u32 = 4;
/// `AUX_HBM2_{MSB,LSB,OFFSET}` readback did not match programmed value.
pub const FAULT_WIN_MISMATCH: u32 = 5;
/// Unknown operating mode or unsupported control flags.
pub const FAULT_BAD_MODE: u32 = 6;
/// Indirection entry operand selector, flags, or patched HBM address failed validation.
pub const FAULT_BAD_ENTRY_ADDR: u32 = 7;
/// `sync_sob_lbu_addr` is misaligned or outside DCORE0..3 SM SOB LBU ranges.
pub const FAULT_BAD_SYNC_ADDR: u32 = 8;
/// Invalid V2 expert geometry, row range, slot flags or reserved fields.
pub const FAULT_BAD_BUCKET: u32 = 9;
/// Invalid V2 FP8 bias or bias requested for a BF16 expert.
pub const FAULT_BAD_BIAS: u32 = 10;
/// CPU exception caught by `_trap` (see `f_ecr`, `f_eret`, `f_efa`, `f_erstatus`).
pub const FAULT_EXCEPTION: u32 = 0xFA17;

// ---------------------------------------------------------------------------
// Indirection Entry Flags & Operand Selectors
// ---------------------------------------------------------------------------

/// Leave the static MME descriptor untouched (stock pass-through).
pub const ENTRY_PASSTHROUGH: u32 = 0;
/// Enable QMAN `WREG_BULK` patching of the operand selected by `operand_sel`.
pub const ENTRY_PATCH_ADDR: u32 = 1 << 0;
/// Enable QMAN `WREG_32` patching of `FP8_BIAS` (`0xB298`).
pub const ENTRY_PATCH_FP8_BIAS: u32 = 1 << 1;
/// Set `MME_CTRL_LO_CMD.NULL_DESC` (bit 15): skip MME compute while firing completion SOBs.
pub const ENTRY_SKIP_NULL_DESC: u32 = 1 << 2;
/// Use `addr_eng1` on `DCORE2_MME_0` (`engine_index == 1`) instead of sharing `addr_eng0`.
pub const ENTRY_PER_ENGINE_ADDR: u32 = 1 << 3;
/// Wait for Sync Manager SOB at `ctrl.sync_sob_lbu_addr` to reach `>= entry.sync_target`.
pub const ENTRY_WAIT_ROUTER_SOB: u32 = 1 << 4;

/// Mask of all defined [`G2cfMmeEntryV1::flags`] bits.
pub const ENTRY_FLAGS_KNOWN_MASK: u32 = ENTRY_PATCH_ADDR
    | ENTRY_PATCH_FP8_BIAS
    | ENTRY_SKIP_NULL_DESC
    | ENTRY_PER_ENGINE_ADDR
    | ENTRY_WAIT_ROUTER_SOB;

/// Operand selector: Tensor A (`ARCH_BASE_ADDR_A_LOW/HIGH`, offset `0xB018`).
pub const OPERAND_A: u32 = 0;
/// Operand selector: Tensor B (`ARCH_BASE_ADDR_B_LOW/HIGH`, offset `0xB020`).
pub const OPERAND_B: u32 = 1;
/// Operand selector: Tensor COUT0 (`ARCH_BASE_ADDR_COUT0_LOW/HIGH`, offset `0xB010`).
pub const OPERAND_COUT0: u32 = 2;

/// MME QMAN register offset for `ARCH_BASE_ADDR_A_LOW` (64-bit bulk pair).
pub const MME_REG_BASE_ADDR_A: u32 = 0xB018;
/// MME QMAN register offset for `ARCH_BASE_ADDR_B_LOW` (64-bit bulk pair).
pub const MME_REG_BASE_ADDR_B: u32 = 0xB020;
/// MME QMAN register offset for `ARCH_BASE_ADDR_COUT0_LOW` (64-bit bulk pair).
pub const MME_REG_BASE_ADDR_COUT0: u32 = 0xB010;
/// MME QMAN register offset for `ARCH_NON_TENSOR_END_FP8_BIAS`.
pub const MME_REG_FP8_BIAS: u32 = 0xB298;
/// MME QMAN register offset for `MME_CTRL_LO_CMD`.
pub const MME_REG_CTRL_LO_CMD: u32 = 0xB004;
/// Bit 15 of `MME_CTRL_LO_CMD`: execute a zero-compute NULL descriptor that still emits SOBs.
pub const MME_CTRL_LO_CMD_NULL_DESC: u32 = 1 << 15;

// ---------------------------------------------------------------------------
// SCAL Override Path Constants
// ---------------------------------------------------------------------------

/// Verified SynapseAI 1.24.2 RFC 6902 JSON Patch path for the Gaudi 2 MME compute cluster binary.
pub const SCAL_MME_OVERRIDE_PATH: &str = "/gaudi2/cores/engine_clusters/1/binary_name";

/// Default binary stem for the G2CFirm MME Engine ARC image (SCAL appends `.bin`).
pub const SCAL_MME_DEFAULT_BINARY_NAME: &str = "eng_g2cf_mme";

// ---------------------------------------------------------------------------
// Frozen ABI Structs
// ---------------------------------------------------------------------------

/// 128-byte DCCM control, configuration, telemetry, and fault block at `0x8000_2400`.
///
/// Host publishes configuration using a strict publish-last sequence protocol:
/// write configuration fields (`0x24..0x47`, `0x6c`), issue a memory barrier, then
/// increment `cfg_seq` (`0x20`). Firmware writes `ack_status` (`0x4c`) and then
/// sets `ack_seq = cfg_seq` (`0x48`) once applied or refused.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct G2cfMmeCtrlV1 {
    /// `0x00`: [`G2CF_MME_MAGIC`] (`0x314D_3247` = `"G2M1"`), written last during boot.
    pub magic: u32,
    /// `0x04`: [`G2CF_MME_ABI_VERSION`] (`1`).
    pub abi_version: u32,
    /// `0x08`: Capabilities including any optional [`report::CAP_REPORTS`] bit.
    pub caps: u32,
    /// `0x0c`: [`STATE_BOOT`], [`STATE_RUN`], or [`STATE_FAULT`].
    pub state: u32,
    /// `0x10`: Mirrors `engine_arc_reg_t.heartbeat` (`0x8000_0004`).
    pub heartbeat: u32,
    /// `0x14`: Hardware `ARC_NUM` (`31` = `DCORE0_MME_0`, `32` = `DCORE2_MME_0`).
    pub arc_num: u32,
    /// `0x18`: Engine index (`0` for `DCORE0_MME_0`, `1` for `DCORE2_MME_0`).
    pub engine_index: u32,
    /// `0x1c`: Last [`FAULT_NONE`]..[`FAULT_EXCEPTION`] code.
    pub fault_code: u32,

    /// `0x20`: Host-incremented config publish sequence (written last).
    pub cfg_seq: u32,
    /// `0x24`: [`MODE_PASSTHROUGH`], [`MODE_INDEXED`], [`MODE_ROUTED`] or [`MODE_BUCKET_V2`].
    pub mode: u32,
    /// `0x28`: Control flags from [`CTRL_FLAGS_KNOWN_MASK`].
    pub flags: u32,
    /// `0x2c`: Low 32 bits of the HBM table VA (32-byte V1 entries or 64-byte V2 experts or runs).
    pub table_hbm_addr_lo: u32,
    /// `0x30`: High 32 bits of 64-bit HBM VA (must match `(hi & 0xFFFF_FF00) == 0x1001_6000`).
    pub table_hbm_addr_hi: u32,
    /// `0x34`: Number of entries in the HBM table (1–512 compact runs, otherwise 1–65536).
    pub table_entries: u32,
    /// `0x38`: Byte offset within the same HBM window for the V1 router or V2 slots.
    pub router_hbm_off: u32,
    /// `0x3c`: Router or slot count (`0` in indexed mode, `1..=65536` otherwise).
    pub router_entries: u32,
    /// `0x40`: Inclusive start `wd_seq` to intercept (`0` = from first activation).
    pub wd_seq_start: u32,
    /// `0x44`: Exclusive end `wd_seq` (`0` = unbounded).
    pub wd_seq_end: u32,

    /// `0x48`: Firmware-echoed sequence number matching `cfg_seq` once applied or refused.
    pub ack_seq: u32,
    /// `0x4c`: [`FAULT_NONE`] on success or a refusal code.
    pub ack_status: u32,
    /// `0x50`: Current `WD_FENCE_AND_EXE` activation sequence counter.
    pub wd_seq: u32,
    /// `0x54`: Total MME activations patched via indirection.
    pub patched_count: u32,
    /// `0x58`: Total MME activations skipped via `MME_CTRL_LO_CMD.NULL_DESC`.
    pub skipped_count: u32,
    /// `0x5c`: Total unmodified pass-through MME activations.
    pub passthrough_count: u32,
    /// `0x60`: Readback of `AUX_HBM2_MSB_ADDR`.
    pub win_msb: u32,
    /// `0x64`: Readback of `AUX_HBM2_LSB_ADDR`.
    pub win_lsb: u32,
    /// `0x68`: Readback of `AUX_HBM2_OFFSET`.
    pub win_ofs: u32,
    /// `0x6c`: Optional DCORE0..3 SM SOB LBU address (`0` when unused).
    pub sync_sob_lbu_addr: u32,

    /// `0x70`: Exception cause register (`ECR`) captured by `_trap`.
    pub f_ecr: u32,
    /// `0x74`: Exception return PC (`ERET`) captured by `_trap`.
    pub f_eret: u32,
    /// `0x78`: Exception faulting address (`EFA`) captured by `_trap`.
    pub f_efa: u32,
    /// `0x7c`: Exception status (`ERSTATUS`) captured by `_trap`.
    pub f_erstatus: u32,
}

/// 32-byte HBM indirection table entry (2 entries per 64-byte ARC D-cache line).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct G2cfMmeEntryV1 {
    /// `0x00`: [`ENTRY_PASSTHROUGH`] or bitmask of `ENTRY_*` flags.
    pub flags: u32,
    /// `0x04`: [`OPERAND_A`] (`0`), [`OPERAND_B`] (`1`), or [`OPERAND_COUT0`] (`2`).
    pub operand_sel: u32,
    /// `0x08`: 64-bit user HBM VA for `DCORE0_MME_0` (or shared if `ENTRY_PER_ENGINE_ADDR` is clear).
    pub addr_eng0: u64,
    /// `0x10`: 64-bit user HBM VA for `DCORE2_MME_0` (used when `ENTRY_PER_ENGINE_ADDR` is set).
    pub addr_eng1: u64,
    /// `0x18`: Value written to `0xB298` (`ARCH_NON_TENSOR_END_FP8_BIAS`) when `ENTRY_PATCH_FP8_BIAS` is set.
    pub fp8_bias: u32,
    /// `0x1c`: Minimum SOB value to poll at `ctrl.sync_sob_lbu_addr` when `ENTRY_WAIT_ROUTER_SOB` is set.
    pub sync_target: u32,
}

// Compile-time ABI layout assertions (MSRV 1.87 compatible).
const _: () = {
    assert!(size_of::<G2cfMmeCtrlV1>() == G2CF_MME_CTRL_SIZE);
    assert!(offset_of!(G2cfMmeCtrlV1, magic) == 0x00);
    assert!(offset_of!(G2cfMmeCtrlV1, abi_version) == 0x04);
    assert!(offset_of!(G2cfMmeCtrlV1, caps) == 0x08);
    assert!(offset_of!(G2cfMmeCtrlV1, state) == 0x0C);
    assert!(offset_of!(G2cfMmeCtrlV1, heartbeat) == 0x10);
    assert!(offset_of!(G2cfMmeCtrlV1, arc_num) == 0x14);
    assert!(offset_of!(G2cfMmeCtrlV1, engine_index) == 0x18);
    assert!(offset_of!(G2cfMmeCtrlV1, fault_code) == 0x1C);
    assert!(offset_of!(G2cfMmeCtrlV1, cfg_seq) == 0x20);
    assert!(offset_of!(G2cfMmeCtrlV1, mode) == 0x24);
    assert!(offset_of!(G2cfMmeCtrlV1, flags) == 0x28);
    assert!(offset_of!(G2cfMmeCtrlV1, table_hbm_addr_lo) == 0x2C);
    assert!(offset_of!(G2cfMmeCtrlV1, table_hbm_addr_hi) == 0x30);
    assert!(offset_of!(G2cfMmeCtrlV1, table_entries) == 0x34);
    assert!(offset_of!(G2cfMmeCtrlV1, router_hbm_off) == 0x38);
    assert!(offset_of!(G2cfMmeCtrlV1, router_entries) == 0x3C);
    assert!(offset_of!(G2cfMmeCtrlV1, wd_seq_start) == 0x40);
    assert!(offset_of!(G2cfMmeCtrlV1, wd_seq_end) == 0x44);
    assert!(offset_of!(G2cfMmeCtrlV1, ack_seq) == 0x48);
    assert!(offset_of!(G2cfMmeCtrlV1, ack_status) == 0x4C);
    assert!(offset_of!(G2cfMmeCtrlV1, wd_seq) == 0x50);
    assert!(offset_of!(G2cfMmeCtrlV1, patched_count) == 0x54);
    assert!(offset_of!(G2cfMmeCtrlV1, skipped_count) == 0x58);
    assert!(offset_of!(G2cfMmeCtrlV1, passthrough_count) == 0x5C);
    assert!(offset_of!(G2cfMmeCtrlV1, win_msb) == 0x60);
    assert!(offset_of!(G2cfMmeCtrlV1, win_lsb) == 0x64);
    assert!(offset_of!(G2cfMmeCtrlV1, win_ofs) == 0x68);
    assert!(offset_of!(G2cfMmeCtrlV1, sync_sob_lbu_addr) == 0x6C);
    assert!(offset_of!(G2cfMmeCtrlV1, f_ecr) == 0x70);
    assert!(offset_of!(G2cfMmeCtrlV1, f_eret) == 0x74);
    assert!(offset_of!(G2cfMmeCtrlV1, f_efa) == 0x78);
    assert!(offset_of!(G2cfMmeCtrlV1, f_erstatus) == 0x7C);

    assert!(size_of::<G2cfMmeEntryV1>() == G2CF_MME_ENTRY_SIZE);
    assert!(offset_of!(G2cfMmeEntryV1, flags) == 0x00);
    assert!(offset_of!(G2cfMmeEntryV1, operand_sel) == 0x04);
    assert!(offset_of!(G2cfMmeEntryV1, addr_eng0) == 0x08);
    assert!(offset_of!(G2cfMmeEntryV1, addr_eng1) == 0x10);
    assert!(offset_of!(G2cfMmeEntryV1, fp8_bias) == 0x18);
    assert!(offset_of!(G2cfMmeEntryV1, sync_target) == 0x1C);
};

// ---------------------------------------------------------------------------
// Computed HBM Window Descriptor
// ---------------------------------------------------------------------------

/// Validated `ARC_REGION6_HBM2` register tuple and table slice inside the 256 MiB window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HbmWindowConfig {
    /// Value for `AUX_HBM2_MSB_ADDR` (`hbm_va >> 32`).
    pub win_msb: u32,
    /// Value for `AUX_HBM2_LSB_ADDR` (`(hbm_va >> 28) & 0xF`).
    pub win_lsb: u32,
    /// Value for `AUX_HBM2_OFFSET` (always `0` for 256 MiB aligned windows).
    pub win_ofs: u32,
    /// Byte offset of the indirection table within `ARC_REGION6_HBM2` (`hbm_va & 0x0FFF_FFFF`).
    pub table_off: u32,
    /// Total byte size of the indirection table (V1 stride 32, V2 stride 64).
    pub table_bytes: u32,
}

// ---------------------------------------------------------------------------
// Encode / Decode Helpers (Explicit Little-Endian)
// ---------------------------------------------------------------------------

impl G2cfMmeCtrlV1 {
    /// Combine `table_hbm_addr_lo` and `table_hbm_addr_hi` into a 64-bit HBM VA.
    #[inline]
    pub const fn table_hbm_addr(&self) -> u64 {
        (self.table_hbm_addr_lo as u64) | ((self.table_hbm_addr_hi as u64) << 32)
    }

    /// Set `table_hbm_addr_lo` and `table_hbm_addr_hi` from a 64-bit HBM VA.
    #[inline]
    pub fn set_table_hbm_addr(&mut self, addr: u64) {
        self.table_hbm_addr_lo = addr as u32;
        self.table_hbm_addr_hi = (addr >> 32) as u32;
    }

    /// Encode into an exact 128-byte little-endian array.
    pub fn to_le_bytes(&self) -> [u8; G2CF_MME_CTRL_SIZE] {
        let mut buf = [0u8; G2CF_MME_CTRL_SIZE];
        self.write_le(&mut buf);
        buf
    }

    /// Write little-endian representation into a 128-byte destination buffer.
    pub fn write_le(&self, dst: &mut [u8; G2CF_MME_CTRL_SIZE]) {
        write_u32_le(dst, 0x00, self.magic);
        write_u32_le(dst, 0x04, self.abi_version);
        write_u32_le(dst, 0x08, self.caps);
        write_u32_le(dst, 0x0C, self.state);
        write_u32_le(dst, 0x10, self.heartbeat);
        write_u32_le(dst, 0x14, self.arc_num);
        write_u32_le(dst, 0x18, self.engine_index);
        write_u32_le(dst, 0x1C, self.fault_code);
        write_u32_le(dst, 0x20, self.cfg_seq);
        write_u32_le(dst, 0x24, self.mode);
        write_u32_le(dst, 0x28, self.flags);
        write_u32_le(dst, 0x2C, self.table_hbm_addr_lo);
        write_u32_le(dst, 0x30, self.table_hbm_addr_hi);
        write_u32_le(dst, 0x34, self.table_entries);
        write_u32_le(dst, 0x38, self.router_hbm_off);
        write_u32_le(dst, 0x3C, self.router_entries);
        write_u32_le(dst, 0x40, self.wd_seq_start);
        write_u32_le(dst, 0x44, self.wd_seq_end);
        write_u32_le(dst, 0x48, self.ack_seq);
        write_u32_le(dst, 0x4C, self.ack_status);
        write_u32_le(dst, 0x50, self.wd_seq);
        write_u32_le(dst, 0x54, self.patched_count);
        write_u32_le(dst, 0x58, self.skipped_count);
        write_u32_le(dst, 0x5C, self.passthrough_count);
        write_u32_le(dst, 0x60, self.win_msb);
        write_u32_le(dst, 0x64, self.win_lsb);
        write_u32_le(dst, 0x68, self.win_ofs);
        write_u32_le(dst, 0x6C, self.sync_sob_lbu_addr);
        write_u32_le(dst, 0x70, self.f_ecr);
        write_u32_le(dst, 0x74, self.f_eret);
        write_u32_le(dst, 0x78, self.f_efa);
        write_u32_le(dst, 0x7C, self.f_erstatus);
    }

    /// Decode from a little-endian byte slice of at least 128 bytes.
    pub fn from_le_bytes(src: &[u8]) -> Result<Self, ProtoError> {
        if src.len() < G2CF_MME_CTRL_SIZE {
            return Err(ProtoError::BufferTooSmall {
                expected: G2CF_MME_CTRL_SIZE,
                actual: src.len(),
            });
        }
        Ok(Self {
            magic: read_u32_le(src, 0x00),
            abi_version: read_u32_le(src, 0x04),
            caps: read_u32_le(src, 0x08),
            state: read_u32_le(src, 0x0C),
            heartbeat: read_u32_le(src, 0x10),
            arc_num: read_u32_le(src, 0x14),
            engine_index: read_u32_le(src, 0x18),
            fault_code: read_u32_le(src, 0x1C),
            cfg_seq: read_u32_le(src, 0x20),
            mode: read_u32_le(src, 0x24),
            flags: read_u32_le(src, 0x28),
            table_hbm_addr_lo: read_u32_le(src, 0x2C),
            table_hbm_addr_hi: read_u32_le(src, 0x30),
            table_entries: read_u32_le(src, 0x34),
            router_hbm_off: read_u32_le(src, 0x38),
            router_entries: read_u32_le(src, 0x3C),
            wd_seq_start: read_u32_le(src, 0x40),
            wd_seq_end: read_u32_le(src, 0x44),
            ack_seq: read_u32_le(src, 0x48),
            ack_status: read_u32_le(src, 0x4C),
            wd_seq: read_u32_le(src, 0x50),
            patched_count: read_u32_le(src, 0x54),
            skipped_count: read_u32_le(src, 0x58),
            passthrough_count: read_u32_le(src, 0x5C),
            win_msb: read_u32_le(src, 0x60),
            win_lsb: read_u32_le(src, 0x64),
            win_ofs: read_u32_le(src, 0x68),
            sync_sob_lbu_addr: read_u32_le(src, 0x6C),
            f_ecr: read_u32_le(src, 0x70),
            f_eret: read_u32_le(src, 0x74),
            f_efa: read_u32_le(src, 0x78),
            f_erstatus: read_u32_le(src, 0x7C),
        })
    }

    /// Decode and verify `magic == G2CF_MME_MAGIC` and `abi_version == G2CF_MME_ABI_VERSION`.
    pub fn parse_verified(src: &[u8]) -> Result<Self, ProtoError> {
        let ctrl = Self::from_le_bytes(src)?;
        if ctrl.magic != G2CF_MME_MAGIC {
            return Err(ProtoError::InvalidMagic {
                expected: G2CF_MME_MAGIC,
                actual: ctrl.magic,
            });
        }
        if ctrl.abi_version != G2CF_MME_ABI_VERSION {
            return Err(ProtoError::UnsupportedVersion {
                expected: G2CF_MME_ABI_VERSION,
                actual: ctrl.abi_version,
            });
        }
        Ok(ctrl)
    }
}

impl G2cfMmeEntryV1 {
    /// Construct a pass-through entry (no operand patching, no skip).
    #[inline]
    pub const fn passthrough() -> Self {
        Self {
            flags: ENTRY_PASSTHROUGH,
            operand_sel: OPERAND_B,
            addr_eng0: 0,
            addr_eng1: 0,
            fp8_bias: 0,
            sync_target: 0,
        }
    }

    /// Construct a conditional `NULL_DESC` skip entry (zero compute, preserves SOB signaling).
    #[inline]
    pub const fn skip_null_desc() -> Self {
        Self {
            flags: ENTRY_SKIP_NULL_DESC,
            operand_sel: 0,
            addr_eng0: 0,
            addr_eng1: 0,
            fp8_bias: 0,
            sync_target: 0,
        }
    }

    /// Construct a shared-address operand patch entry (optional `fp8_bias`).
    #[inline]
    pub const fn patch_shared(operand_sel: u32, addr: u64, fp8_bias: Option<u32>) -> Self {
        match fp8_bias {
            Some(bias) => Self {
                flags: ENTRY_PATCH_ADDR | ENTRY_PATCH_FP8_BIAS,
                operand_sel,
                addr_eng0: addr,
                addr_eng1: 0,
                fp8_bias: bias,
                sync_target: 0,
            },
            None => Self {
                flags: ENTRY_PATCH_ADDR,
                operand_sel,
                addr_eng0: addr,
                addr_eng1: 0,
                fp8_bias: 0,
                sync_target: 0,
            },
        }
    }

    /// Construct a per-engine operand patch entry (`addr_eng0` for DCORE0, `addr_eng1` for DCORE2).
    #[inline]
    pub const fn patch_per_engine(
        operand_sel: u32,
        addr_eng0: u64,
        addr_eng1: u64,
        fp8_bias: Option<u32>,
    ) -> Self {
        let base_flags = ENTRY_PATCH_ADDR | ENTRY_PER_ENGINE_ADDR;
        match fp8_bias {
            Some(bias) => Self {
                flags: base_flags | ENTRY_PATCH_FP8_BIAS,
                operand_sel,
                addr_eng0,
                addr_eng1,
                fp8_bias: bias,
                sync_target: 0,
            },
            None => Self {
                flags: base_flags,
                operand_sel,
                addr_eng0,
                addr_eng1,
                fp8_bias: 0,
                sync_target: 0,
            },
        }
    }

    /// Encode into an exact 32-byte little-endian array.
    pub fn to_le_bytes(&self) -> [u8; G2CF_MME_ENTRY_SIZE] {
        let mut buf = [0u8; G2CF_MME_ENTRY_SIZE];
        self.write_le(&mut buf);
        buf
    }

    /// Write little-endian representation into a 32-byte destination buffer.
    pub fn write_le(&self, dst: &mut [u8; G2CF_MME_ENTRY_SIZE]) {
        write_u32_le(dst, 0x00, self.flags);
        write_u32_le(dst, 0x04, self.operand_sel);
        write_u64_le(dst, 0x08, self.addr_eng0);
        write_u64_le(dst, 0x10, self.addr_eng1);
        write_u32_le(dst, 0x18, self.fp8_bias);
        write_u32_le(dst, 0x1C, self.sync_target);
    }

    /// Decode from a little-endian byte slice of at least 32 bytes.
    pub fn from_le_bytes(src: &[u8]) -> Result<Self, ProtoError> {
        if src.len() < G2CF_MME_ENTRY_SIZE {
            return Err(ProtoError::BufferTooSmall {
                expected: G2CF_MME_ENTRY_SIZE,
                actual: src.len(),
            });
        }
        Ok(Self {
            flags: read_u32_le(src, 0x00),
            operand_sel: read_u32_le(src, 0x04),
            addr_eng0: read_u64_le(src, 0x08),
            addr_eng1: read_u64_le(src, 0x10),
            fp8_bias: read_u32_le(src, 0x18),
            sync_target: read_u32_le(src, 0x1C),
        })
    }

    /// Resolve the effective patched HBM address for `engine_index` (`0` or `1`).
    #[inline]
    pub const fn addr_for_engine(&self, engine_index: u32) -> u64 {
        if (self.flags & ENTRY_PER_ENGINE_ADDR) != 0 && engine_index == 1 {
            self.addr_eng1
        } else {
            self.addr_eng0
        }
    }
}

// ---------------------------------------------------------------------------
// Hardware Mapping & Validation Helpers
// ---------------------------------------------------------------------------

/// Map a Gaudi 2 MME compute `ARC_NUM` (`31` or `32`) to its `engine_index` (`0` or `1`).
#[inline]
pub const fn mme_engine_index_from_arc_num(arc_num: u32) -> Option<u32> {
    match arc_num {
        G2CF_MME_ARC_NUM_ENG0 => Some(0),
        G2CF_MME_ARC_NUM_ENG1 => Some(1),
        _ => None,
    }
}

/// Map an operand selector (`0..=2`) to its Gaudi 2 MME base-address register offset.
#[inline]
pub const fn operand_base_addr_reg(operand_sel: u32) -> Option<u32> {
    match operand_sel {
        OPERAND_A => Some(MME_REG_BASE_ADDR_A),
        OPERAND_B => Some(MME_REG_BASE_ADDR_B),
        OPERAND_COUT0 => Some(MME_REG_BASE_ADDR_COUT0),
        _ => None,
    }
}

/// Compute the ARC LBU address for Sync Manager SOB `(dcore, sob_id)`.
#[inline]
pub const fn sm_sob_lbu_addr(dcore: u32, sob_id: u32) -> Option<u32> {
    if dcore >= 4 || sob_id >= SM_SOB_COUNT_PER_DCORE {
        return None;
    }
    Some(DCORE0_SM_SOB_LBU_BASE + dcore * 0x0020_0000 + sob_id * 4)
}

/// Validate that a 64-bit user HBM VA carries the Gaudi 2 user HBM high-32 prefix.
#[inline]
pub const fn is_valid_user_hbm_va(addr: u64) -> bool {
    let hi = (addr >> 32) as u32;
    (hi & G2CF_HBM_VA_PREFIX_MASK) == G2CF_HBM_VA_PREFIX_VAL
}

/// Validate an HBM indirection table base address and entry count against
/// prefix, 32-byte alignment, entry limits (`1..=65536`), and 256 MiB window bounds.
///
/// Returns the exact `ARC_REGION6_HBM2` register tuple on success, or the matching
/// `FAULT_*` code (`FAULT_BAD_HBM_PREFIX` or `FAULT_TABLE_OOB`) on failure.
pub const fn validate_hbm_table_window(
    table_hbm_addr: u64,
    table_entries: u32,
) -> Result<HbmWindowConfig, u32> {
    validate_table_window(table_hbm_addr, table_entries, G2CF_MME_ENTRY_SIZE as u32)
}

// Both table formats require base alignment equal to their power-of-two stride.
const fn validate_table_window(
    table_hbm_addr: u64,
    table_entries: u32,
    stride: u32,
) -> Result<HbmWindowConfig, u32> {
    if !is_valid_user_hbm_va(table_hbm_addr) {
        return Err(FAULT_BAD_HBM_PREFIX);
    }
    if (table_hbm_addr & (stride as u64 - 1)) != 0 {
        return Err(FAULT_TABLE_OOB);
    }
    if table_entries < G2CF_MME_TABLE_MIN_ENTRIES || table_entries > G2CF_MME_TABLE_MAX_ENTRIES {
        return Err(FAULT_TABLE_OOB);
    }
    let table_bytes = table_entries * stride;
    let lo = table_hbm_addr as u32;
    let hi = (table_hbm_addr >> 32) as u32;
    let table_off = lo & G2CF_HBM_WINDOW_MASK;
    match table_off.checked_add(table_bytes) {
        Some(end) if end <= G2CF_HBM_WINDOW_SIZE => Ok(HbmWindowConfig {
            win_msb: hi,
            win_lsb: (lo >> 28) & 0xF,
            win_ofs: 0,
            table_off,
            table_bytes,
        }),
        _ => Err(FAULT_TABLE_OOB),
    }
}

/// Validate a DCORE0..3 Sync Manager SOB ARC LBU address (4-byte aligned, or `0` when unused).
///
/// Returns `Err(FAULT_BAD_SYNC_ADDR)` if misaligned or outside the four DCORE SM SOB ranges.
pub const fn validate_sync_sob_lbu_addr(addr: u32) -> Result<(), u32> {
    if addr == 0 {
        return Ok(());
    }
    if (addr & 3) != 0 {
        return Err(FAULT_BAD_SYNC_ADDR);
    }
    let in_dcore0 = addr >= DCORE0_SM_SOB_LBU_BASE && addr <= DCORE0_SM_SOB_LBU_END;
    let in_dcore1 = addr >= DCORE1_SM_SOB_LBU_BASE && addr <= DCORE1_SM_SOB_LBU_END;
    let in_dcore2 = addr >= DCORE2_SM_SOB_LBU_BASE && addr <= DCORE2_SM_SOB_LBU_END;
    let in_dcore3 = addr >= DCORE3_SM_SOB_LBU_BASE && addr <= DCORE3_SM_SOB_LBU_END;
    if in_dcore0 || in_dcore1 || in_dcore2 || in_dcore3 {
        Ok(())
    } else {
        Err(FAULT_BAD_SYNC_ADDR)
    }
}

/// Validate an HBM indirection entry before applying it to a QMAN `WD_FENCE_AND_EXE` slot.
///
/// Returns `Err(FAULT_BAD_ENTRY_ADDR)` on unknown flag bits, invalid `operand_sel`, or
/// patched addresses outside the Gaudi 2 user HBM VA prefix. `ENTRY_SKIP_NULL_DESC`
/// entries skip address patching and do not require valid HBM operand pointers.
///
/// The firmware ignores unknown flag bits, and each engine checks its own
/// address only. An engine that refuses its address runs the stock product
/// without the patch, while the other one runs the patched product. Check
/// every entry here before it is published. An entry that waits for a counter
/// also needs one in the control block, which this function does not see.
pub const fn validate_entry(entry: &G2cfMmeEntryV1) -> Result<(), u32> {
    if (entry.flags & !ENTRY_FLAGS_KNOWN_MASK) != 0 {
        return Err(FAULT_BAD_ENTRY_ADDR);
    }
    if (entry.flags & ENTRY_SKIP_NULL_DESC) != 0 {
        return Ok(());
    }
    if (entry.flags & ENTRY_PATCH_ADDR) != 0 {
        if operand_base_addr_reg(entry.operand_sel).is_none() {
            return Err(FAULT_BAD_ENTRY_ADDR);
        }
        if !is_valid_user_hbm_va(entry.addr_eng0) {
            return Err(FAULT_BAD_ENTRY_ADDR);
        }
        if (entry.flags & ENTRY_PER_ENGINE_ADDR) != 0 && !is_valid_user_hbm_va(entry.addr_eng1) {
            return Err(FAULT_BAD_ENTRY_ADDR);
        }
    }
    Ok(())
}

/// Validate host-published configuration fields in [`G2cfMmeCtrlV1`].
///
/// Returns:
/// - `Ok(None)` in [`MODE_PASSTHROUGH`]
/// - `Ok(Some(HbmWindowConfig))` in [`MODE_INDEXED`], [`MODE_ROUTED`] or [`MODE_BUCKET_V2`]
/// - `Err(FAULT_*)` on an invalid configuration, with the refusal codes of the ABI
///
/// This check is the gate. In modes 0 to 2 the firmware accepts settings that
/// are refused here: unknown flag bits, the early end without Compact, the
/// virtual TPC wait in modes 0 and 1, a bad synchronization address in mode 0
/// and an end that does not lie above the start in modes 1 and 2. It also looks
/// at the mode, the table and the router before the synchronization address.
/// Never publish a block that this function refuses and expect the firmware to
/// refuse it too. The early end also needs its bit in `caps`, which is not
/// part of the configuration and is not checked here.
pub const fn validate_ctrl_config(ctrl: &G2cfMmeCtrlV1) -> Result<Option<HbmWindowConfig>, u32> {
    if (ctrl.flags & !CTRL_FLAGS_KNOWN_MASK) != 0
        || (ctrl.flags & CTRL_FLAG_COMPACT_BUCKETS != 0 && ctrl.mode != MODE_BUCKET_V2)
        || (ctrl.flags & CTRL_FLAG_COMPACT_EARLY_END != 0
            && ctrl.flags & CTRL_FLAG_COMPACT_BUCKETS == 0)
        || (ctrl.flags & CTRL_FLAG_WAIT_VIRT_TPC_SOB != 0
            && !matches!(ctrl.mode, MODE_ROUTED | MODE_BUCKET_V2))
    {
        return Err(FAULT_BAD_MODE);
    }
    // V2 checks window bounds before consulting the optional synchronization address.
    let bucket = if ctrl.mode == MODE_BUCKET_V2 {
        match v2::validate_bucket_window(ctrl) {
            Ok(win) => win,
            Err(code) => return Err(code),
        }
    } else {
        None
    };
    if (ctrl.flags & CTRL_FLAG_ROUTER_SYNC_SOB) != 0 && ctrl.sync_sob_lbu_addr == 0 {
        return Err(FAULT_BAD_SYNC_ADDR);
    }
    if let Err(code) = validate_sync_sob_lbu_addr(ctrl.sync_sob_lbu_addr) {
        return Err(code);
    }

    match ctrl.mode {
        MODE_PASSTHROUGH | MODE_BUCKET_V2 => Ok(bucket),
        MODE_INDEXED => {
            let win = match validate_hbm_table_window(ctrl.table_hbm_addr(), ctrl.table_entries) {
                Ok(w) => w,
                Err(code) => return Err(code),
            };
            if ctrl.wd_seq_end != 0 && ctrl.wd_seq_end <= ctrl.wd_seq_start {
                return Err(FAULT_TABLE_OOB);
            }
            Ok(Some(win))
        }
        MODE_ROUTED => {
            let win = match validate_hbm_table_window(ctrl.table_hbm_addr(), ctrl.table_entries) {
                Ok(w) => w,
                Err(code) => return Err(code),
            };
            if ctrl.router_entries == 0 || ctrl.router_entries > G2CF_MME_ROUTER_MAX_ENTRIES {
                return Err(FAULT_TABLE_OOB);
            }
            if (ctrl.router_hbm_off & 1) != 0 {
                return Err(FAULT_TABLE_OOB);
            }
            let router_bytes = ctrl.router_entries * 2;
            match ctrl.router_hbm_off.checked_add(router_bytes) {
                Some(end) if end <= G2CF_HBM_WINDOW_SIZE => {}
                _ => return Err(FAULT_TABLE_OOB),
            }
            if ctrl.wd_seq_end != 0 && ctrl.wd_seq_end <= ctrl.wd_seq_start {
                return Err(FAULT_TABLE_OOB);
            }
            Ok(Some(win))
        }
        _ => Err(FAULT_BAD_MODE),
    }
}

// ---------------------------------------------------------------------------
// SCAL RFC 6902 Override JSON Helper (#![no_std] friendly)
// ---------------------------------------------------------------------------

/// Zero-allocation formatter for the SynapseAI 1.24.2 `SCAL_CFG_OVERRIDE_PATH`
/// RFC 6902 JSON Patch targeting `/gaudi2/cores/engine_clusters/1/binary_name`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScalMmeOverrideJson<'a> {
    binary_name: &'a str,
}

impl<'a> ScalMmeOverrideJson<'a> {
    /// Return the configured binary stem (without `.bin`).
    #[inline]
    pub const fn binary_name(&self) -> &'a str {
        self.binary_name
    }

    /// Format the JSON patch directly into a caller-provided `#![no_std]` byte buffer.
    pub fn write_to_buf(&self, dst: &mut [u8]) -> Result<usize, ProtoError> {
        struct SliceWriter<'b> {
            buf: &'b mut [u8],
            pos: usize,
        }
        impl fmt::Write for SliceWriter<'_> {
            fn write_str(&mut self, s: &str) -> fmt::Result {
                let bytes = s.as_bytes();
                if self.pos + bytes.len() > self.buf.len() {
                    return Err(fmt::Error);
                }
                self.buf[self.pos..self.pos + bytes.len()].copy_from_slice(bytes);
                self.pos += bytes.len();
                Ok(())
            }
        }
        let mut w = SliceWriter { buf: dst, pos: 0 };
        fmt::write(&mut w, format_args!("{self}")).map_err(|_| ProtoError::BufferTooSmall {
            expected: self.binary_name.len() + 128,
            actual: w.buf.len(),
        })?;
        Ok(w.pos)
    }
}

impl fmt::Display for ScalMmeOverrideJson<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[\n  {\n    \"op\": \"replace\",\n    \"path\": \"")?;
        f.write_str(SCAL_MME_OVERRIDE_PATH)?;
        f.write_str("\",\n    \"value\": \"")?;
        for ch in self.binary_name.chars() {
            match ch {
                '"' => f.write_str("\\\"")?,
                '\\' => f.write_str("\\\\")?,
                '\n' => f.write_str("\\n")?,
                '\r' => f.write_str("\\r")?,
                '\t' => f.write_str("\\t")?,
                c if (c as u32) < 0x20 => write!(f, "\\u{:04x}", c as u32)?,
                c => write!(f, "{c}")?,
            }
        }
        f.write_str("\"\n  }\n]\n")
    }
}

/// Build an RFC 6902 `SCAL_CFG_OVERRIDE_PATH` JSON patch replacing the Gaudi 2
/// MME compute cluster binary name (`engine_clusters[1]`).
///
/// Pass the filename stem without `.bin` (e.g. `"eng_g2cf_mme"`), as SCAL appends `.bin`.
#[inline]
pub const fn scal_mme_override_json(binary_name: &str) -> ScalMmeOverrideJson<'_> {
    ScalMmeOverrideJson { binary_name }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_and_magic_match_frozen_abi() {
        assert_eq!(G2CF_MME_CTRL_DCCM_OFF, 0x2400);
        assert_eq!(G2CF_MME_CTRL_ARC_ADDR, 0x8000_2400);
        assert_eq!(G2CF_MME_MAGIC, u32::from_le_bytes(*b"G2M1"));
        assert_eq!(G2CF_MME_MAGIC, 0x314D_3247);
        assert_eq!(G2CF_MME_ABI_VERSION, 1);

        assert_eq!(mme_engine_index_from_arc_num(31), Some(0));
        assert_eq!(mme_engine_index_from_arc_num(32), Some(1));
        assert_eq!(mme_engine_index_from_arc_num(30), None);
        assert_eq!(mme_engine_index_from_arc_num(33), None);

        assert_eq!(CAP_PASSTHROUGH, 1 << 0);
        assert_eq!(CAP_INDIRECT_V1, 1 << 1);
        assert_eq!(CAP_COND_SKIP, 1 << 2);
        assert_eq!(CAP_FP8_BIAS, 1 << 3);
        assert_eq!(CAP_ROUTER_IDX, 1 << 4);
        assert_eq!(CAP_ROUTER_SYNC, 1 << 5);
        assert_eq!(CAP_WAIT_VIRT_TPC_SOB, 1 << 6);
        assert_eq!(CAP_INDIRECT_V2, 1 << 7);
        assert_eq!(CAP_V2, 0xFF);
        assert_eq!(CAP_ALL, 0x1FF);

        assert_eq!(MODE_PASSTHROUGH, 0);
        assert_eq!(MODE_INDEXED, 1);
        assert_eq!(MODE_ROUTED, 2);
        assert_eq!(MODE_BUCKET_V2, 3);

        assert_eq!(CTRL_FLAG_RESET_ON_ALLOC_BARRIER, 1 << 0);
        assert_eq!(CTRL_FLAG_RESET_ON_DISPATCH_ECB, 1 << 1);
        assert_eq!(CTRL_FLAG_INV_DCACHE_PER_ENTRY, 1 << 2);
        assert_eq!(CTRL_FLAG_ROUTER_SYNC_SOB, 1 << 3);
        assert_eq!(CTRL_FLAG_WAIT_VIRT_TPC_SOB, 1 << 4);

        assert_eq!(STATE_BOOT, 0);
        assert_eq!(STATE_RUN, 1);
        assert_eq!(STATE_FAULT, 0xFA17);

        assert_eq!(FAULT_NONE, 0);
        assert_eq!(FAULT_BAD_ARC_NUM, 1);
        assert_eq!(FAULT_BAD_HS_ADDR, 2);
        assert_eq!(FAULT_BAD_HBM_PREFIX, 3);
        assert_eq!(FAULT_TABLE_OOB, 4);
        assert_eq!(FAULT_WIN_MISMATCH, 5);
        assert_eq!(FAULT_BAD_MODE, 6);
        assert_eq!(FAULT_BAD_ENTRY_ADDR, 7);
        assert_eq!(FAULT_BAD_SYNC_ADDR, 8);
        assert_eq!(FAULT_BAD_BUCKET, 9);
        assert_eq!(FAULT_BAD_BIAS, 10);
        assert_eq!(FAULT_EXCEPTION, 0xFA17);

        assert_eq!(ENTRY_PASSTHROUGH, 0);
        assert_eq!(ENTRY_PATCH_ADDR, 1 << 0);
        assert_eq!(ENTRY_PATCH_FP8_BIAS, 1 << 1);
        assert_eq!(ENTRY_SKIP_NULL_DESC, 1 << 2);
        assert_eq!(ENTRY_PER_ENGINE_ADDR, 1 << 3);
        assert_eq!(ENTRY_WAIT_ROUTER_SOB, 1 << 4);

        assert_eq!(operand_base_addr_reg(OPERAND_A), Some(0xB018));
        assert_eq!(operand_base_addr_reg(OPERAND_B), Some(0xB020));
        assert_eq!(operand_base_addr_reg(OPERAND_COUT0), Some(0xB010));
        assert_eq!(operand_base_addr_reg(3), None);
    }

    #[test]
    fn ctrl_v1_le_roundtrip_and_field_offsets() {
        let mut ctrl = G2cfMmeCtrlV1 {
            magic: G2CF_MME_MAGIC,
            abi_version: G2CF_MME_ABI_VERSION,
            caps: CAP_ALL,
            state: STATE_RUN,
            heartbeat: 0x1234_5678,
            arc_num: G2CF_MME_ARC_NUM_ENG0,
            engine_index: 0,
            fault_code: FAULT_NONE,
            cfg_seq: 7,
            mode: MODE_ROUTED,
            flags: CTRL_FLAG_RESET_ON_DISPATCH_ECB
                | CTRL_FLAG_INV_DCACHE_PER_ENTRY
                | CTRL_FLAG_ROUTER_SYNC_SOB,
            table_hbm_addr_lo: 0x0100_0000,
            table_hbm_addr_hi: 0x1001_6005,
            table_entries: 256,
            router_hbm_off: 0x0200_0000,
            router_entries: 64,
            wd_seq_start: 4,
            wd_seq_end: 68,
            ack_seq: 7,
            ack_status: FAULT_NONE,
            wd_seq: 12,
            patched_count: 10,
            skipped_count: 2,
            passthrough_count: 4,
            win_msb: 0x1001_6005,
            win_lsb: 0,
            win_ofs: 0,
            sync_sob_lbu_addr: 0xF410_0100,
            f_ecr: 0xAA00_0001,
            f_eret: 0x4000_4124,
            f_efa: 0x6000_0040,
            f_erstatus: 0x0000_6F00,
        };
        let bytes = ctrl.to_le_bytes();
        assert_eq!(bytes.len(), 128);
        assert_eq!(&bytes[0x00..0x04], b"G2M1");
        assert_eq!(read_u32_le(&bytes, 0x6C), 0xF410_0100);
        assert_eq!(read_u32_le(&bytes, 0x7C), 0x0000_6F00);

        let decoded = G2cfMmeCtrlV1::parse_verified(&bytes).unwrap();
        assert_eq!(decoded, ctrl);
        assert_eq!(decoded.table_hbm_addr(), 0x1001_6005_0100_0000);

        ctrl.set_table_hbm_addr(0x1001_60FF_2345_6780);
        assert_eq!(ctrl.table_hbm_addr_hi, 0x1001_60FF);
        assert_eq!(ctrl.table_hbm_addr_lo, 0x2345_6780);

        // Short buffer rejected
        assert!(matches!(
            G2cfMmeCtrlV1::from_le_bytes(&bytes[..127]),
            Err(ProtoError::BufferTooSmall {
                expected: 128,
                actual: 127
            })
        ));
        // Bad magic rejected
        let mut bad_magic = bytes;
        bad_magic[0] ^= 1;
        assert!(matches!(
            G2cfMmeCtrlV1::parse_verified(&bad_magic),
            Err(ProtoError::InvalidMagic { .. })
        ));
        // Bad version rejected
        let mut bad_ver = bytes;
        write_u32_le(&mut bad_ver, 0x04, 2);
        assert!(matches!(
            G2cfMmeCtrlV1::parse_verified(&bad_ver),
            Err(ProtoError::UnsupportedVersion {
                expected: 1,
                actual: 2
            })
        ));
    }

    #[test]
    fn entry_v1_le_roundtrip_and_engine_selection() {
        let mut e = G2cfMmeEntryV1::patch_per_engine(
            OPERAND_B,
            0x1001_6001_1000_0000,
            0x1001_6001_1004_0000,
            Some(0x0007_0007),
        );
        e.flags |= ENTRY_WAIT_ROUTER_SOB;
        e.sync_target = 42;

        let raw = e.to_le_bytes();
        assert_eq!(raw.len(), 32);
        assert_eq!(read_u32_le(&raw, 0x00), e.flags);
        assert_eq!(read_u32_le(&raw, 0x04), OPERAND_B);
        assert_eq!(read_u64_le(&raw, 0x08), 0x1001_6001_1000_0000);
        assert_eq!(read_u64_le(&raw, 0x10), 0x1001_6001_1004_0000);
        assert_eq!(read_u32_le(&raw, 0x18), 0x0007_0007);
        assert_eq!(read_u32_le(&raw, 0x1C), 42);

        let parsed = G2cfMmeEntryV1::from_le_bytes(&raw).unwrap();
        assert_eq!(parsed, e);
        assert_eq!(parsed.addr_for_engine(0), 0x1001_6001_1000_0000);
        assert_eq!(parsed.addr_for_engine(1), 0x1001_6001_1004_0000);

        let shared = G2cfMmeEntryV1::patch_shared(OPERAND_A, 0x1001_6000_0010_0000, None);
        assert_eq!(shared.addr_for_engine(0), 0x1001_6000_0010_0000);
        assert_eq!(shared.addr_for_engine(1), 0x1001_6000_0010_0000);

        assert!(matches!(
            G2cfMmeEntryV1::from_le_bytes(&raw[..31]),
            Err(ProtoError::BufferTooSmall {
                expected: 32,
                actual: 31
            })
        ));
    }

    #[test]
    fn validate_hbm_table_window_bounds_and_prefix() {
        // Nominal valid window (hi=0x1001_6000, lo=0x3100_0000 -> win_lsb=3, off=0x0100_0000)
        let win = validate_hbm_table_window(0x1001_6000_3100_0000, 1024).unwrap();
        assert_eq!(win.win_msb, 0x1001_6000);
        assert_eq!(win.win_lsb, 3);
        assert_eq!(win.win_ofs, 0);
        assert_eq!(win.table_off, 0x0100_0000);
        assert_eq!(win.table_bytes, 1024 * 32);

        // Exact end of 256 MiB window succeeds (offset 0x0FFF_FFE0 + 32 == 0x1000_0000)
        let exact_end = validate_hbm_table_window(0x1001_60FF_0FFF_FFE0, 1).unwrap();
        assert_eq!(exact_end.win_msb, 0x1001_60FF);
        assert_eq!(
            exact_end.table_off + exact_end.table_bytes,
            G2CF_HBM_WINDOW_SIZE
        );

        // Crossing 256 MiB window boundary fails with FAULT_TABLE_OOB
        assert_eq!(
            validate_hbm_table_window(0x1001_6000_0FFF_FFE0, 2),
            Err(FAULT_TABLE_OOB)
        );
        assert_eq!(
            validate_hbm_table_window(0x1001_6000_1FFF_FF00, 16),
            Err(FAULT_TABLE_OOB)
        );

        // Unaligned base address fails with FAULT_TABLE_OOB
        assert_eq!(
            validate_hbm_table_window(0x1001_6000_0100_0010, 4),
            Err(FAULT_TABLE_OOB)
        );

        // Entry count bounds: 0 and 65537 rejected; 65536 accepted
        assert_eq!(
            validate_hbm_table_window(0x1001_6000_0000_0000, 0),
            Err(FAULT_TABLE_OOB)
        );
        assert_eq!(
            validate_hbm_table_window(0x1001_6000_0000_0000, 65_537),
            Err(FAULT_TABLE_OOB)
        );
        assert!(validate_hbm_table_window(0x1001_6000_0000_0000, 65_536).is_ok());

        // Bad HBM high-32 prefix fails with FAULT_BAD_HBM_PREFIX
        assert_eq!(
            validate_hbm_table_window(0xDEAD_0000_0100_0000, 4),
            Err(FAULT_BAD_HBM_PREFIX)
        );
        assert_eq!(
            validate_hbm_table_window(0x1001_6100_0100_0000, 4),
            Err(FAULT_BAD_HBM_PREFIX)
        );
        assert_eq!(
            validate_hbm_table_window(0x0000_0000_0100_0000, 4),
            Err(FAULT_BAD_HBM_PREFIX)
        );
    }

    #[test]
    fn validate_sync_sob_lbu_addresses() {
        // Unused (0) is valid
        assert_eq!(validate_sync_sob_lbu_addr(0), Ok(()));

        // All 4 DCORE boundaries are valid
        for dcore in 0..4 {
            let first = sm_sob_lbu_addr(dcore, 0).unwrap();
            let last = sm_sob_lbu_addr(dcore, 8191).unwrap();
            assert_eq!(validate_sync_sob_lbu_addr(first), Ok(()));
            assert_eq!(validate_sync_sob_lbu_addr(last), Ok(()));
            // Misaligned inside range rejected
            assert_eq!(
                validate_sync_sob_lbu_addr(first + 2),
                Err(FAULT_BAD_SYNC_ADDR)
            );
            // One word past last SOB (MON region) rejected
            assert_eq!(
                validate_sync_sob_lbu_addr(last + 4),
                Err(FAULT_BAD_SYNC_ADDR)
            );
        }
        assert_eq!(sm_sob_lbu_addr(4, 0), None);
        assert_eq!(sm_sob_lbu_addr(0, 8192), None);

        // Non-SOB DCORE/LBU addresses rejected
        assert_eq!(
            validate_sync_sob_lbu_addr(0xF400_0000),
            Err(FAULT_BAD_SYNC_ADDR)
        );
        assert_eq!(
            validate_sync_sob_lbu_addr(0xF420_0000),
            Err(FAULT_BAD_SYNC_ADDR)
        );
        assert_eq!(
            validate_sync_sob_lbu_addr(0xF410_8000),
            Err(FAULT_BAD_SYNC_ADDR)
        );
        assert_eq!(
            validate_sync_sob_lbu_addr(0xF490_0000),
            Err(FAULT_BAD_SYNC_ADDR)
        );
        assert_eq!(
            validate_sync_sob_lbu_addr(0x8000_2400),
            Err(FAULT_BAD_SYNC_ADDR)
        );
    }

    #[test]
    fn validate_entries_including_null_desc_skip() {
        // Passthrough
        assert_eq!(validate_entry(&G2cfMmeEntryV1::passthrough()), Ok(()));

        // Conditional NULL_DESC skip (zeroed addresses allowed!)
        let skip = G2cfMmeEntryV1::skip_null_desc();
        assert_eq!(skip.flags, ENTRY_SKIP_NULL_DESC);
        assert_eq!(validate_entry(&skip), Ok(()));

        // Valid shared patch
        let ok_shared = G2cfMmeEntryV1::patch_shared(OPERAND_B, 0x1001_6012_4000_0000, Some(0x11));
        assert_eq!(validate_entry(&ok_shared), Ok(()));

        // Valid per-engine patch
        let ok_per_eng = G2cfMmeEntryV1::patch_per_engine(
            OPERAND_COUT0,
            0x1001_6000_1000_0000,
            0x1001_6000_2000_0000,
            None,
        );
        assert_eq!(validate_entry(&ok_per_eng), Ok(()));

        // Bad operand selector
        let bad_op = G2cfMmeEntryV1::patch_shared(3, 0x1001_6000_1000_0000, None);
        assert_eq!(validate_entry(&bad_op), Err(FAULT_BAD_ENTRY_ADDR));

        // Bad addr_eng0 prefix
        let bad_a0 = G2cfMmeEntryV1::patch_shared(OPERAND_B, 0x0000_0000_1000_0000, None);
        assert_eq!(validate_entry(&bad_a0), Err(FAULT_BAD_ENTRY_ADDR));

        // Bad addr_eng1 prefix when PER_ENGINE_ADDR set
        let bad_a1 = G2cfMmeEntryV1::patch_per_engine(
            OPERAND_B,
            0x1001_6000_1000_0000,
            0x1001_7000_2000_0000,
            None,
        );
        assert_eq!(validate_entry(&bad_a1), Err(FAULT_BAD_ENTRY_ADDR));

        // Unknown entry flag bit rejected
        let bad_flag = G2cfMmeEntryV1 {
            flags: 1 << 31,
            ..G2cfMmeEntryV1::passthrough()
        };
        assert_eq!(validate_entry(&bad_flag), Err(FAULT_BAD_ENTRY_ADDR));
    }

    #[test]
    fn validate_ctrl_config_modes_and_refusals() {
        // Default passthrough succeeds with None window
        let mut ctrl = G2cfMmeCtrlV1::default();
        assert_eq!(validate_ctrl_config(&ctrl), Ok(None));

        // Indexed mode valid
        ctrl.mode = MODE_INDEXED;
        ctrl.set_table_hbm_addr(0x1001_6000_0100_0000);
        ctrl.table_entries = 16;
        let win = validate_ctrl_config(&ctrl).unwrap().unwrap();
        assert_eq!(win.win_msb, 0x1001_6000);
        assert_eq!(win.win_lsb, 0);
        assert_eq!(win.table_off, 0x0100_0000);

        // Bad mode rejected
        ctrl.mode = 99;
        assert_eq!(validate_ctrl_config(&ctrl), Err(FAULT_BAD_MODE));

        // Routed mode requires valid router_hbm_off and router_entries
        ctrl.mode = MODE_ROUTED;
        ctrl.router_entries = 0;
        assert_eq!(validate_ctrl_config(&ctrl), Err(FAULT_TABLE_OOB));

        ctrl.router_entries = 8;
        ctrl.router_hbm_off = 0x0200_0001; // odd byte alignment
        assert_eq!(validate_ctrl_config(&ctrl), Err(FAULT_TABLE_OOB));

        ctrl.router_hbm_off = 0x0FFF_FFF8; // 8 * 2 = 16 bytes -> overflows 256 MiB
        assert_eq!(validate_ctrl_config(&ctrl), Err(FAULT_TABLE_OOB));

        ctrl.router_hbm_off = 0x0200_0000;
        assert!(validate_ctrl_config(&ctrl).is_ok());

        // Invalid wd_seq range
        ctrl.wd_seq_start = 10;
        ctrl.wd_seq_end = 10;
        assert_eq!(validate_ctrl_config(&ctrl), Err(FAULT_TABLE_OOB));
        ctrl.wd_seq_end = 11;
        assert!(validate_ctrl_config(&ctrl).is_ok());

        // ROUTER_SYNC_SOB flag requires non-zero valid DCORE SM SOB address
        ctrl.flags = CTRL_FLAG_ROUTER_SYNC_SOB;
        ctrl.sync_sob_lbu_addr = 0;
        assert_eq!(validate_ctrl_config(&ctrl), Err(FAULT_BAD_SYNC_ADDR));
        ctrl.sync_sob_lbu_addr = 0xF410_9000;
        assert_eq!(validate_ctrl_config(&ctrl), Err(FAULT_BAD_SYNC_ADDR));
        ctrl.sync_sob_lbu_addr = 0xF450_0080;
        assert!(validate_ctrl_config(&ctrl).is_ok());
    }

    #[test]
    fn scal_mme_override_json_formats_exact_rfc6902_patch() {
        let mut buf = [0u8; 256];
        let patch = scal_mme_override_json(SCAL_MME_DEFAULT_BINARY_NAME);
        let len = patch.write_to_buf(&mut buf).unwrap();
        let text = core::str::from_utf8(&buf[..len]).unwrap();
        assert!(text.contains("\"op\": \"replace\""));
        assert!(text.contains("\"path\": \"/gaudi2/cores/engine_clusters/1/binary_name\""));
        assert!(text.contains("\"value\": \"eng_g2cf_mme\""));

        // Escaping test
        let escaped = scal_mme_override_json("eng_\"test\"");
        let len2 = escaped.write_to_buf(&mut buf).unwrap();
        let text2 = core::str::from_utf8(&buf[..len2]).unwrap();
        assert!(text2.contains("\"value\": \"eng_\\\"test\\\"\""));
    }
}
