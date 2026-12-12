//! Integration layout audit for `g2cf-proto` ABI structs and parsers.
//!
//! Scope: integration-level re-verification (from outside the crate) of the
//! sizes/offsets already asserted by in-module `const _` blocks in
//! `comms.rs`, `cpucp.rs` and `boot_desc.rs`, plus negative/edge-case
//! behaviour of the public parsers/encoders. Expected values below are
//! derived by hand-counting the `#[repr(C)]` field lists in
//! `crates/g2cf-proto/src/*.rs` and cross-checked against
//! `docs/CORPUS_TRACEABILITY.md`; the test oracle is the field layout
//! itself, not the constants under test (raw buffers are built with
//! `to_le_bytes` at hand-computed offsets).
//!
//! # Discrepancies spotted: `docs/CORPUS_TRACEABILITY.md` vs `crates/g2cf-proto`
//!
//! Reported only — neither file is edited by this audit.
//!
//! * D1 (missing type): traceability row "CPU-CP PQ/CQ/EQ" lists
//!   `hl_agg_eq_header`, but `cpucp.rs` defines no `HlAggEqHeader`
//!   (only `HlEqHeader`/`HlEqEntry`). The aggregate EQ header layout is
//!   therefore unverified by any struct in the crate.
//! * D2 (missing type): row "COMMS Loader Protocol" lists
//!   `lkd_fw_comms_msg`, but `comms.rs` defines no `LkdFwCommsMsg`;
//!   only its 16 B header (`CommsMsgHeader`) is modelled, the combined
//!   header+payload message is not a single struct.
//! * D3 (missing constants): row "Boot / Flash / FIT" cites SPI slots
//!   `0x20000..0xD0000`, but no slot-range constants exist in
//!   `g2cf-proto`; `boot_desc.rs` only has `FLASH_IMG_PTR_OFFSET =
//!   0x60000`, `FLASH_IMAGE_SWITCH_OFFSET = 0x61000` and
//!   `FLASH_FAKE_SEC_OFFSET = 0x1700E8`. The cited range itself is
//!   unrepresented (its interior point `0x60000` does appear).
//! * D4 (merged concepts): row "Memory Map" writes
//!   `DRAM_PHYS_BASE = 0x1001_0000_0000_0000` with parenthetical
//!   "(96 MiB FW)". In `mem_map.rs` the 96 MiB figure is a separate
//!   constant (`DRAM_RSVD_FW_SIZE_MB = 96`); `DRAM_PHYS_BASE` alone
//!   carries no size. Value agrees, presentation conflates the two.
//! * D5 (cosmetic naming): docs spell the GIC register
//!   `mmGIC_DISTRIBUTOR__5_GICD_SETSPI_NSR` (double underscore) while
//!   `regs.rs` has `MM_GIC_DISTRIBUTOR_5_GICD_SETSPI_NSR` (single).
//!   The value `0x0480_0040` agrees on both sides.
//! * D6 (coverage gap, not a contradiction): the traceability matrix
//!   states explicit sizes only for `cpu_dyn_regs` (58 `__le32`) and
//!   `hl_fit_sec_desc` (`HFIT` 3552 B). The other eleven ABI sizes
//!   audited in §1 below rest solely on the in-code `const _` asserts;
//!   the doc neither confirms nor contradicts them.
//! * D7 (sparse naming): docs cite `SCRATCHPAD_1..31`
//!   (`0x4C4B104..0x4C4B17C`); `regs.rs` reproduces the range via
//!   `scratchpad_reg(idx) = 0x4C4_B100 + 4*idx` but names only a sparse
//!   subset of indices (no named constants for 0, 16, 17, 22, 29).
//!   All named values agree with the documented range endpoints.
//!
//! Everything else sampled agrees exactly: `CFG_BASE`, flash/SRAM
//! bases and sizes, ARC local windows, `ArcRegion` IDs, `comms_cmd`
//! `0..=10`, `comms_sts` `0..=5`, queue register offsets, scratchpad /
//! boot-status / mailbox addresses, `NXT`/`PTR`/`HFIT` magics, the
//! `0x2C` ARC container header (`[4]=0x1A`, `[5]=2`, `[6]=0`),
//! `CPU_ID_* 0..=68`, DCCM queue offsets `0x500/0x520/0x540/0x560`,
//! and the `0xFFF0` + word-swapped BE-trailer SPI chunking rule.

use std::mem::{align_of, offset_of, size_of};

use g2cf_proto::ProtoError;
use g2cf_proto::arc_engine::{
    ARC_FW_INIT_CONFIG_VER, ArcContainerHeader, ArcImageKind, ENGINE_ARC_CONTAINER_HDR_SIZE,
    ENGINE_ARC_DCCM_SIZE, ENGINE_ARC_HBM_IMAGE_SIZE, ENGINE_ARC_MAGIC_BYTES, SCHED_ARC_MAGIC_BYTES,
};
use g2cf_proto::boot_desc::{
    FIT_PUB_KEY_SIZE, FIT_SEC_DESC_SIZE, FIT_SIGNATURE_SIZE, HL_FW_BOOT_MAGIC,
    HL_FW_IMG_DESC_MAGIC, HlFitSecDesc, HlFwBootPtrsHeader, HlFwImgDesc,
};
use g2cf_proto::comms::{
    COMMS_COMMAND_SIZE_MASK, CommsCmd, CommsCommand, CommsDescHeader, CommsMsgHeader, CommsRamType,
    CommsStatus, CommsSts, CpuDynRegs, LkdFwAsciiMsg, LkdFwBinningInfo, LkdFwCommsDesc,
};
use g2cf_proto::cpucp::{CpucpInfo, CpucpNicInfo, CpucpPacket, HlBd, HlEqEntry, HlEqHeader};
use g2cf_proto::mem_map::{
    ARC_BOOT_DCCM_BASE, ARC_BOOT_ICCM_SIZE, ARC_BOOT_SP_SRAM_BASE, ARC_BOOT_SRAM_BASE,
    DRAM_PHYS_BASE, MGMT_ICCM_LOAD_ADDR, PID_ICCM_LOAD_ADDR, SCRATCHPAD_SRAM_ADDR,
    SCRATCHPAD_SRAM_SIZE, SRAM_BASE_ADDR, SRAM_SIZE, soc64_to_arc32_boot,
};

// ---------------------------------------------------------------------------
// 1. Exact ABI struct sizes, alignments and key field offsets
// ---------------------------------------------------------------------------

#[test]
fn comms_struct_sizes() {
    assert_eq!(size_of::<LkdFwCommsDesc>(), 1280);
    assert_eq!(size_of::<CpuDynRegs>(), 232);
    assert_eq!(size_of::<CpuDynRegs>(), 58 * 4);
    assert_eq!(size_of::<LkdFwBinningInfo>(), 88);
    assert_eq!(size_of::<CommsDescHeader>(), 16);
    assert_eq!(size_of::<CommsMsgHeader>(), 16);
    assert_eq!(size_of::<LkdFwAsciiMsg>(), 136);
}

#[test]
fn comms_struct_alignments() {
    assert_eq!(align_of::<CpuDynRegs>(), 4);
    assert_eq!(align_of::<LkdFwBinningInfo>(), 8); // contains u64 fields
    assert_eq!(align_of::<CommsDescHeader>(), 4);
    assert_eq!(align_of::<CommsMsgHeader>(), 4);
    assert_eq!(align_of::<LkdFwAsciiMsg>(), 1); // all-u8 struct
    assert_eq!(align_of::<LkdFwCommsDesc>(), 8); // contains u64 img_addr
}

#[test]
fn cpu_dyn_regs_offsets() {
    // 38 named u32 fields, then reserved0, gic_rot, reserved1, eng_arc,
    // and a 20-word reserved tail: every field is one word apart.
    assert_eq!(offset_of!(CpuDynRegs, cpu_pq_base_addr_low), 0);
    assert_eq!(offset_of!(CpuDynRegs, cpu_pq_base_addr_high), 4);
    assert_eq!(offset_of!(CpuDynRegs, cpu_pq_length), 8);
    assert_eq!(offset_of!(CpuDynRegs, cpu_pq_init_status), 12);
    assert_eq!(offset_of!(CpuDynRegs, cpu_eq_base_addr_low), 16);
    assert_eq!(offset_of!(CpuDynRegs, cpu_eq_length), 24);
    assert_eq!(offset_of!(CpuDynRegs, cpu_eq_ci), 28);
    assert_eq!(offset_of!(CpuDynRegs, cpu_cq_base_addr_low), 32);
    assert_eq!(offset_of!(CpuDynRegs, cpu_pf_pq_pi), 44);
    assert_eq!(offset_of!(CpuDynRegs, cpu_boot_dev_sts0), 48);
    assert_eq!(offset_of!(CpuDynRegs, cpu_boot_err0), 56);
    assert_eq!(offset_of!(CpuDynRegs, cpu_boot_status), 64);
    assert_eq!(offset_of!(CpuDynRegs, fw_upd_sts), 68);
    assert_eq!(offset_of!(CpuDynRegs, kmd_msg_to_cpu), 96);
    assert_eq!(offset_of!(CpuDynRegs, cpu_cmd_status_to_host), 100);
    assert_eq!(offset_of!(CpuDynRegs, gic_host_pi_upd_irq), 104);
    assert_eq!(offset_of!(CpuDynRegs, reserved0), 136);
    assert_eq!(offset_of!(CpuDynRegs, gic_rot_qm_irq_ctrl), 140);
    assert_eq!(offset_of!(CpuDynRegs, eng_arc_irq_ctrl), 148);
    assert_eq!(offset_of!(CpuDynRegs, reserved2), 152);
    // Tail: 152 + 20*4 == 232 == size, i.e. no trailing padding.
    assert_eq!(
        offset_of!(CpuDynRegs, reserved2) + 20 * 4,
        size_of::<CpuDynRegs>()
    );
}

#[test]
fn binning_info_offsets() {
    assert_eq!(offset_of!(LkdFwBinningInfo, tpc_mask_l), 0);
    assert_eq!(offset_of!(LkdFwBinningInfo, dec_mask), 8);
    assert_eq!(offset_of!(LkdFwBinningInfo, dram_mask), 12);
    assert_eq!(offset_of!(LkdFwBinningInfo, edma_mask), 16);
    assert_eq!(offset_of!(LkdFwBinningInfo, mme_mask_l), 20);
    assert_eq!(offset_of!(LkdFwBinningInfo, mme_mask_h), 24);
    assert_eq!(offset_of!(LkdFwBinningInfo, rot_mask), 28);
    assert_eq!(offset_of!(LkdFwBinningInfo, xbar_mask), 32);
    assert_eq!(offset_of!(LkdFwBinningInfo, reserved0), 36);
    // u64 after nine 4/8-byte words: 8-aligned at 40, not 36+4 packed.
    assert_eq!(offset_of!(LkdFwBinningInfo, tpc_mask_h), 40);
    assert_eq!(offset_of!(LkdFwBinningInfo, nic_mask), 48);
    assert_eq!(offset_of!(LkdFwBinningInfo, reserved1), 56);
    assert_eq!(offset_of!(LkdFwBinningInfo, reserved1) + 8 * 4, 88);
}

#[test]
fn comms_header_and_ascii_offsets() {
    assert_eq!(offset_of!(CommsDescHeader, magic), 0);
    assert_eq!(offset_of!(CommsDescHeader, crc32), 4);
    assert_eq!(offset_of!(CommsDescHeader, size), 8);
    assert_eq!(offset_of!(CommsDescHeader, version), 10);
    assert_eq!(offset_of!(CommsDescHeader, reserved), 11);

    assert_eq!(offset_of!(CommsMsgHeader, magic), 0);
    assert_eq!(offset_of!(CommsMsgHeader, crc32), 4);
    assert_eq!(offset_of!(CommsMsgHeader, size), 8);
    assert_eq!(offset_of!(CommsMsgHeader, version), 10);
    assert_eq!(offset_of!(CommsMsgHeader, msg_type), 11);
    assert_eq!(offset_of!(CommsMsgHeader, reserved), 12);

    assert_eq!(offset_of!(LkdFwAsciiMsg, valid), 0);
    assert_eq!(offset_of!(LkdFwAsciiMsg, msg_lvl), 1);
    assert_eq!(offset_of!(LkdFwAsciiMsg, reserved), 2);
    assert_eq!(offset_of!(LkdFwAsciiMsg, msg), 8);
    assert_eq!(offset_of!(LkdFwAsciiMsg, msg) + 128, 136);
}

#[test]
fn comms_desc_offsets() {
    assert_eq!(offset_of!(LkdFwCommsDesc, header), 0);
    assert_eq!(offset_of!(LkdFwCommsDesc, cpu_dyn_regs), 16);
    assert_eq!(offset_of!(LkdFwCommsDesc, fuse_ver), 248); // 16 + 232
    assert_eq!(offset_of!(LkdFwCommsDesc, cur_fw_ver), 376); // 248 + 128
    assert_eq!(offset_of!(LkdFwCommsDesc, reserved0), 504); // 376 + 128
    assert_eq!(offset_of!(LkdFwCommsDesc, img_addr), 632); // 504 + 128
    assert_eq!(offset_of!(LkdFwCommsDesc, binning_info), 640); // 632 + 8
    assert_eq!(offset_of!(LkdFwCommsDesc, ascii_msg), 728); // 640 + 88
    assert_eq!(offset_of!(LkdFwCommsDesc, rsvd_mem_size_mb), 1272); // 728 + 4*136
    assert_eq!(offset_of!(LkdFwCommsDesc, reserved1), 1276);
    // Derived header bookkeeping must agree with the raw layout.
    assert_eq!(LkdFwCommsDesc::HEADER_SIZE, 16);
    assert_eq!(LkdFwCommsDesc::PAYLOAD_SIZE, 1280 - 16);
}

#[test]
fn cpucp_struct_sizes_and_offsets() {
    assert_eq!(size_of::<HlBd>(), 16);
    assert_eq!(offset_of!(HlBd, ptr), 0);
    assert_eq!(offset_of!(HlBd, len), 8);
    assert_eq!(offset_of!(HlBd, ctl), 12);
    assert_eq!(align_of::<HlBd>(), 8);

    assert_eq!(size_of::<CpucpPacket>(), 24);
    assert_eq!(offset_of!(CpucpPacket, value_or_addr), 0);
    assert_eq!(offset_of!(CpucpPacket, ctl), 8);
    assert_eq!(offset_of!(CpucpPacket, fence), 12);
    assert_eq!(offset_of!(CpucpPacket, arg0), 16);
    assert_eq!(offset_of!(CpucpPacket, arg1), 20);
    assert_eq!(align_of::<CpucpPacket>(), 8);

    assert_eq!(size_of::<HlEqHeader>(), 8);
    assert_eq!(offset_of!(HlEqHeader, flags), 0);
    assert_eq!(offset_of!(HlEqHeader, size), 2);
    assert_eq!(offset_of!(HlEqHeader, ctl), 4);

    assert_eq!(size_of::<HlEqEntry>(), 64);
    assert_eq!(offset_of!(HlEqEntry, hdr), 0);
    assert_eq!(offset_of!(HlEqEntry, data), 8);
    assert_eq!(offset_of!(HlEqEntry, data) + 56, 64);
    // The EQ ring length constant and the entry size are distinct
    // quantities that happen to share the value 64; pin both.
    assert_eq!(g2cf_proto::cpucp::HL_EQ_LENGTH, 64);
}

#[test]
fn cpucp_info_offsets() {
    assert_eq!(size_of::<CpucpInfo>(), 1768);
    assert_eq!(align_of::<CpucpInfo>(), 8);
    assert_eq!(offset_of!(CpucpInfo, sensors), 0);
    assert_eq!(offset_of!(CpucpInfo, kernel_version), 1024); // 128 * 8
    assert_eq!(offset_of!(CpucpInfo, rot_binning_mask), 1152); // 1024 + 128
    assert_eq!(offset_of!(CpucpInfo, card_type), 1156);
    assert_eq!(offset_of!(CpucpInfo, fuse_version), 1172);
    assert_eq!(offset_of!(CpucpInfo, thermal_version), 1300);
    assert_eq!(offset_of!(CpucpInfo, cpucp_version), 1428);
    assert_eq!(offset_of!(CpucpInfo, infineon_second_stage_version), 1556);
    // u64 dram_size is 8-aligned: one padding word after offset 1556.
    assert_eq!(offset_of!(CpucpInfo, dram_size), 1560);
    assert_eq!(offset_of!(CpucpInfo, card_name), 1568);
    assert_eq!(offset_of!(CpucpInfo, tpc_binning_mask), 1584);
    assert_eq!(offset_of!(CpucpInfo, decoder_binning_mask), 1592);
    assert_eq!(offset_of!(CpucpInfo, sram_binning), 1600);
    assert_eq!(offset_of!(CpucpInfo, sec_info), 1608);
    assert_eq!(offset_of!(CpucpInfo, cpld_timestamp), 1612);
    assert_eq!(offset_of!(CpucpInfo, pll_map), 1616);
    assert_eq!(offset_of!(CpucpInfo, mme_binning_mask), 1632);
    assert_eq!(offset_of!(CpucpInfo, fw_os_version), 1640);
    assert_eq!(offset_of!(CpucpInfo, fw_os_version) + 128, 1768);
}

#[test]
fn cpucp_nic_info_offsets() {
    assert_eq!(size_of::<CpucpNicInfo>(), 2232);
    assert_eq!(align_of::<CpucpNicInfo>(), 8);
    assert_eq!(offset_of!(CpucpNicInfo, mac_addrs), 0);
    assert_eq!(offset_of!(CpucpNicInfo, link_mask), 768); // 128 * 6
    assert_eq!(offset_of!(CpucpNicInfo, pol_tx_mask), 784); // 768 + 2*8
    assert_eq!(offset_of!(CpucpNicInfo, pol_rx_mask), 848); // 784 + 8*8
    assert_eq!(offset_of!(CpucpNicInfo, link_ext_mask), 912);
    assert_eq!(offset_of!(CpucpNicInfo, qsfp_eeprom), 928);
    assert_eq!(offset_of!(CpucpNicInfo, auto_neg_mask), 1952); // 928 + 1024
    assert_eq!(offset_of!(CpucpNicInfo, serdes_type), 1968);
    assert_eq!(offset_of!(CpucpNicInfo, tx_swap_map), 1970);
    assert_eq!(offset_of!(CpucpNicInfo, reserved), 2226); // 1970 + 128*2
    assert_eq!(offset_of!(CpucpNicInfo, reserved) + 6, 2232);
}

#[test]
fn boot_desc_sizes_and_offsets() {
    assert_eq!(size_of::<HlFwBootPtrsHeader>(), 16);
    assert_eq!(offset_of!(HlFwBootPtrsHeader, next), 0);
    assert_eq!(offset_of!(HlFwBootPtrsHeader, mod_ptr), 4);
    assert_eq!(offset_of!(HlFwBootPtrsHeader, magic), 8);
    assert_eq!(offset_of!(HlFwBootPtrsHeader, count), 12);

    assert_eq!(size_of::<HlFwImgDesc>(), 108);
    assert_eq!(align_of::<HlFwImgDesc>(), 4);
    assert_eq!(offset_of!(HlFwImgDesc, magic), 0);
    assert_eq!(offset_of!(HlFwImgDesc, desc_ver), 4);
    assert_eq!(offset_of!(HlFwImgDesc, idx), 8);
    assert_eq!(offset_of!(HlFwImgDesc, offset), 12);
    assert_eq!(offset_of!(HlFwImgDesc, size), 20);
    assert_eq!(offset_of!(HlFwImgDesc, load_high), 28);
    assert_eq!(offset_of!(HlFwImgDesc, load_low), 36);
    assert_eq!(offset_of!(HlFwImgDesc, chksum), 44);
    assert_eq!(offset_of!(HlFwImgDesc, chksum) + 2 * 32, 108);

    assert_eq!(size_of::<HlFitSecDesc>(), 3552);
    assert_eq!(FIT_SEC_DESC_SIZE, 3552);
    assert_eq!(offset_of!(HlFitSecDesc, magic_number), 0);
    assert_eq!(offset_of!(HlFitSecDesc, desc_version_min), 4);
    assert_eq!(offset_of!(HlFitSecDesc, desc_version_maj), 6);
    assert_eq!(offset_of!(HlFitSecDesc, desc_size), 8);
    assert_eq!(offset_of!(HlFitSecDesc, img_size), 12);
    assert_eq!(offset_of!(HlFitSecDesc, sec_version), 16);
    assert_eq!(offset_of!(HlFitSecDesc, key_num), 18);
    assert_eq!(offset_of!(HlFitSecDesc, reserved), 20);
    assert_eq!(offset_of!(HlFitSecDesc, pub_key), 24);
    assert_eq!(offset_of!(HlFitSecDesc, signature), 24 + FIT_PUB_KEY_SIZE);
    // Header (24) + key (3144) + signature (384) must tile the struct.
    assert_eq!(24 + FIT_PUB_KEY_SIZE + FIT_SIGNATURE_SIZE, 3552);
    assert_eq!(FIT_PUB_KEY_SIZE, 3144);
    assert_eq!(FIT_SIGNATURE_SIZE, 384);
}

#[test]
fn arc_container_header_wire_size() {
    // The on-disk header is 11 dwords; the decoded Rust struct is a
    // different (smaller) in-memory representation, so pin the wire
    // size constant rather than size_of::<ArcContainerHeader>().
    assert_eq!(ENGINE_ARC_CONTAINER_HDR_SIZE, 0x2C);
    assert_eq!(ENGINE_ARC_CONTAINER_HDR_SIZE, 44);
    assert_eq!(ENGINE_ARC_MAGIC_BYTES.len(), 16);
    assert_eq!(SCHED_ARC_MAGIC_BYTES.len(), 16);
    assert_ne!(ENGINE_ARC_MAGIC_BYTES, SCHED_ARC_MAGIC_BYTES);
    // Layout arithmetic used by ArcContainerHeader::new.
    let hdr = ArcContainerHeader::new(
        ArcImageKind::Engine,
        ENGINE_ARC_DCCM_SIZE,
        ENGINE_ARC_HBM_IMAGE_SIZE,
    );
    assert_eq!(hdr.dccm_offset, 44);
    assert_eq!(hdr.hbm_offset, 44 + ENGINE_ARC_DCCM_SIZE);
    assert_eq!(hdr.version, ARC_FW_INIT_CONFIG_VER);
    assert_eq!(hdr.version, 0x1A);
}

// ---------------------------------------------------------------------------
// 2. Negative / edge-case tests
// ---------------------------------------------------------------------------

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

#[test]
fn comms_command_new_size_bounds() {
    // Size field is 25 bits (COMMS_COMMAND_SIZE_MASK = 0x01FF_FFFF).
    assert_eq!(COMMS_COMMAND_SIZE_MASK, 0x01FF_FFFF);
    assert!(CommsCommand::new(CommsCmd::Noop, 0).is_ok());
    assert!(CommsCommand::new(CommsCmd::Exec, 1).is_ok());
    assert!(CommsCommand::new(CommsCmd::Exec, COMMS_COMMAND_SIZE_MASK).is_ok());
    assert_eq!(
        CommsCommand::new(CommsCmd::Exec, COMMS_COMMAND_SIZE_MASK + 1),
        Err(ProtoError::OutOfRange)
    );
    assert_eq!(
        CommsCommand::new(CommsCmd::Exec, u32::MAX),
        Err(ProtoError::OutOfRange)
    );
    // Every command accepts the maximum size; rejection is size-only.
    for cmd in [
        CommsCmd::Noop,
        CommsCmd::ClrSts,
        CommsCmd::RstState,
        CommsCmd::PrepDesc,
        CommsCmd::DataRdy,
        CommsCmd::Exec,
        CommsCmd::RstDev,
        CommsCmd::GotoWfe,
        CommsCmd::SkipBmc,
        CommsCmd::LowPllOpp,
        CommsCmd::PrepDescElbi,
    ] {
        assert!(
            CommsCommand::new(cmd, COMMS_COMMAND_SIZE_MASK).is_ok(),
            "{cmd:?}"
        );
        assert_eq!(
            CommsCommand::new(cmd, COMMS_COMMAND_SIZE_MASK + 1),
            Err(ProtoError::OutOfRange),
            "{cmd:?}"
        );
    }
}

#[test]
fn comms_command_encode_decode_roundtrip() {
    for (cmd, size) in [
        (CommsCmd::Noop, 0u32),
        (CommsCmd::PrepDesc, 0x12_3456),
        (CommsCmd::PrepDescElbi, COMMS_COMMAND_SIZE_MASK),
        (CommsCmd::GotoWfe, 4),
    ] {
        let enc = CommsCommand::new(cmd, size).unwrap();
        let raw = enc.encode();
        // Bit layout: cmd at [31:27], size at [24:0]; bits [26:25] zero.
        assert_eq!((raw >> 27) & 0x1F, cmd as u32);
        assert_eq!(raw & COMMS_COMMAND_SIZE_MASK, size);
        assert_eq!(raw & 0x0600_0000, 0, "gap bits must be encoded as zero");
        assert_eq!(CommsCommand::decode(raw), Ok(enc));
    }
    // Known wire word, counted by hand: PrepDesc(3)<<27 | 0x123456.
    let raw = (3u32 << 27) | 0x12_3456;
    assert_eq!(
        CommsCommand::decode(raw),
        Ok(CommsCommand {
            cmd: CommsCmd::PrepDesc,
            size: 0x12_3456
        })
    );
}

#[test]
fn comms_command_decode_rejects_unknown_cmd() {
    // Command field is 5 bits wide (values 11..=31 are unassigned).
    for bad in [11u32, 12, 15, 16, 31] {
        let raw = (bad << 27) | 0x42;
        assert_eq!(
            CommsCommand::decode(raw),
            Err(ProtoError::UnknownVariant(bad)),
            "cmd={bad}"
        );
    }
    // Boundary: highest valid command (10) decodes, 11 does not.
    assert!(CommsCommand::decode(10u32 << 27).is_ok());
    assert!(CommsCommand::decode(11u32 << 27).is_err());
    // Gap bits [26:25] are ignored by decode (neither cmd nor size).
    let base = CommsCommand::new(CommsCmd::Exec, 0x100).unwrap().encode();
    assert_eq!(
        CommsCommand::decode(base | 0x0600_0000),
        CommsCommand::decode(base)
    );
    // All-ones word hits the unknown-command path, not a panic.
    assert_eq!(
        CommsCommand::decode(u32::MAX),
        Err(ProtoError::UnknownVariant(31))
    );
}

#[test]
fn comms_status_unaligned_rejected() {
    for off in [1u32, 2, 3, 5, 6, 7, 0x81, 0xFFFF_FFFF, u32::MAX - 1] {
        assert_eq!(
            CommsStatus::from_byte_offset(CommsSts::Ok, CommsRamType::Sram, off),
            Err(ProtoError::InvalidAlignment),
            "off={off:#x}"
        );
    }
    // Alignment is checked before range: unaligned + huge still
    // reports InvalidAlignment.
    assert_eq!(
        CommsStatus::from_byte_offset(CommsSts::Ok, CommsRamType::Dram, 0xFFFF_FFFF),
        Err(ProtoError::InvalidAlignment)
    );
}

#[test]
fn comms_status_range_and_roundtrip() {
    // Offset field is 26 bits of words: max byte offset 0x0FFF_FFFC.
    let max = CommsStatus::from_byte_offset(CommsSts::Ok, CommsRamType::Sram, 0x0FFF_FFFC).unwrap();
    assert_eq!(max.byte_offset(), 0x0FFF_FFFC);
    assert_eq!(CommsStatus::decode(max.encode()), Ok(max));
    // First aligned offset past the field, and the top of the u32 range.
    assert_eq!(
        CommsStatus::from_byte_offset(CommsSts::Ok, CommsRamType::Sram, 0x1000_0000),
        Err(ProtoError::OutOfRange)
    );
    assert_eq!(
        CommsStatus::from_byte_offset(CommsSts::Ok, CommsRamType::Sram, 0xFFFF_FFFC),
        Err(ProtoError::OutOfRange)
    );
    assert_eq!(
        CommsStatus::from_byte_offset(CommsSts::Ok, CommsRamType::Sram, 0)
            .unwrap()
            .byte_offset(),
        0
    );
    // Roundtrip across status / ram-type / offset combinations.
    for (sts, ram, off) in [
        (CommsSts::Noop, CommsRamType::Sram, 0u32),
        (CommsSts::Ack, CommsRamType::Dram, 4),
        (CommsSts::TimeoutErr, CommsRamType::Dram, 0x80_0000),
        (CommsSts::ValidErr, CommsRamType::Sram, 0x0FFF_FFFC),
    ] {
        let s = CommsStatus::from_byte_offset(sts, ram, off).unwrap();
        assert_eq!(s.byte_offset(), off);
        // Hand-counted layout: status [31:28], ram [27:26], words [25:0].
        assert_eq!((s.encode() >> 28) & 0xF, sts as u32);
        assert_eq!((s.encode() >> 26) & 0x3, ram as u32);
        assert_eq!(CommsStatus::decode(s.encode()), Ok(s));
    }
}

#[test]
fn comms_status_decode_rejects_unknown_fields() {
    // Status values 6..=15 and RAM types 2..=3 are unassigned.
    for bad_sts in [6u32, 7, 15] {
        let raw = (bad_sts << 28) | 4; // RAM type 0 (Sram) in bits [27:26]
        assert_eq!(
            CommsStatus::decode(raw),
            Err(ProtoError::UnknownVariant(bad_sts)),
            "sts={bad_sts}"
        );
    }
    for bad_ram in [2u32, 3] {
        let raw = (2u32 << 28) | (bad_ram << 26) | 4;
        assert_eq!(
            CommsStatus::decode(raw),
            Err(ProtoError::UnknownVariant(bad_ram)),
            "ram={bad_ram}"
        );
    }
    // Status is decoded (and rejected) before the RAM type.
    let raw = (6u32 << 28) | (2 << 26);
    assert_eq!(CommsStatus::decode(raw), Err(ProtoError::UnknownVariant(6)));
}

fn sealed_desc() -> LkdFwCommsDesc {
    let mut desc = LkdFwCommsDesc {
        img_addr: 0x1000_FFFF_FD10_0000,
        rsvd_mem_size_mb: 96,
        ..Default::default()
    };
    desc.seal();
    desc
}

#[test]
fn comms_desc_verify_accepts_sealed_and_newer_version() {
    let desc = sealed_desc();
    assert_eq!(desc.verify(), Ok(()));
    // Version check is a minimum (>= 3): a newer header version with
    // the same body still verifies (header bytes are outside the CRC).
    let mut newer = desc;
    newer.header.version = 4;
    assert_eq!(newer.verify(), Ok(()));
    let mut much_newer = desc;
    much_newer.header.version = u8::MAX;
    assert_eq!(much_newer.verify(), Ok(()));
}

#[test]
fn comms_desc_verify_rejects_corrupt_magic() {
    for bad in [0u32, 0x4843_444E, u32::MAX] {
        let mut desc = sealed_desc();
        desc.header.magic = bad;
        assert_eq!(
            desc.verify(),
            Err(ProtoError::InvalidMagic {
                expected: g2cf_proto::comms::HL_COMMS_DESC_MAGIC,
                actual: bad,
            }),
            "magic={bad:#x}"
        );
    }
}

#[test]
fn comms_desc_verify_rejects_old_version_and_bad_size() {
    for bad_ver in [0u8, 1, 2] {
        let mut desc = sealed_desc();
        desc.header.version = bad_ver;
        assert_eq!(
            desc.verify(),
            Err(ProtoError::UnsupportedVersion {
                expected: 3,
                actual: u32::from(bad_ver),
            }),
            "version={bad_ver}"
        );
    }
    for bad_size in [0u16, 1263, 1265, u16::MAX] {
        let mut desc = sealed_desc();
        desc.header.size = bad_size;
        assert_eq!(
            desc.verify(),
            Err(ProtoError::InvalidSize {
                expected: 1264,
                actual: usize::from(bad_size),
            }),
            "size={bad_size}"
        );
    }
}

#[test]
fn comms_desc_verify_rejects_crc_corruption() {
    // Single-bit flips at the start, middle and end of the CRC body.
    let mut by_img = sealed_desc();
    by_img.img_addr ^= 1;
    assert!(matches!(
        by_img.verify(),
        Err(ProtoError::CrcMismatch { .. })
    ));

    let mut by_fuse = sealed_desc();
    by_fuse.fuse_ver[0] ^= 0xFF;
    assert!(matches!(
        by_fuse.verify(),
        Err(ProtoError::CrcMismatch { .. })
    ));

    let mut by_tail = sealed_desc();
    by_tail.rsvd_mem_size_mb ^= 1;
    assert!(matches!(
        by_tail.verify(),
        Err(ProtoError::CrcMismatch { .. })
    ));

    // Corrupting the stored CRC itself is also a mismatch, and the
    // error reports stored-vs-computed in that order.
    let mut by_crc = sealed_desc();
    let stored = by_crc.header.crc32;
    by_crc.header.crc32 ^= 1;
    match by_crc.verify() {
        Err(ProtoError::CrcMismatch { expected, actual }) => {
            assert_eq!(expected, stored ^ 1);
            assert_eq!(actual, stored);
        }
        other => panic!("expected CrcMismatch, got {other:?}"),
    }
    // Check order: magic is reported before version/size/CRC.
    let mut multi = sealed_desc();
    multi.header.magic = 0;
    multi.header.version = 0;
    multi.img_addr ^= 1;
    assert!(matches!(
        multi.verify(),
        Err(ProtoError::InvalidMagic { .. })
    ));
}

fn fit_buf(magic: u32, desc_size: u32) -> Vec<u8> {
    let mut buf = vec![0u8; FIT_SEC_DESC_SIZE];
    put_u32(&mut buf, 0, magic);
    put_u16(&mut buf, 4, 0); // desc_version_min
    put_u16(&mut buf, 6, 1); // desc_version_maj
    put_u32(&mut buf, 8, desc_size);
    put_u32(&mut buf, 12, 4096); // img_size
    put_u16(&mut buf, 16, 11); // sec_version
    put_u16(&mut buf, 18, 1); // key_num
    buf[24] = 0xAA; // first pub_key byte
    buf[24 + FIT_PUB_KEY_SIZE - 1] = 0xBB; // last pub_key byte
    buf[24 + FIT_PUB_KEY_SIZE] = 0xCC; // first signature byte
    buf[FIT_SEC_DESC_SIZE - 1] = 0x55; // last signature byte
    buf
}

#[test]
fn fit_sec_desc_parse_valid_and_fields() {
    let buf = fit_buf(
        g2cf_proto::boot_desc::FIT_SEC_MAGIC,
        FIT_SEC_DESC_SIZE as u32,
    );
    let desc = HlFitSecDesc::parse(&buf).unwrap();
    assert_eq!(desc.magic_number, g2cf_proto::boot_desc::FIT_SEC_MAGIC);
    assert_eq!(desc.desc_version_min, 0);
    assert_eq!(desc.desc_version_maj, 1);
    assert_eq!(desc.desc_size, 3552);
    assert_eq!(desc.img_size, 4096);
    assert_eq!(desc.sec_version, 11);
    assert_eq!(desc.key_num, 1);
    assert_eq!(desc.pub_key[0], 0xAA);
    assert_eq!(desc.pub_key[FIT_PUB_KEY_SIZE - 1], 0xBB);
    assert_eq!(desc.signature[0], 0xCC);
    assert_eq!(desc.signature[FIT_SIGNATURE_SIZE - 1], 0x55);
    // Trailing bytes past 3552 are ignored, not an error.
    let mut longer = buf.clone();
    longer.extend_from_slice(&[0xEE; 64]);
    assert_eq!(HlFitSecDesc::parse(&longer).unwrap(), desc);
}

#[test]
fn fit_sec_desc_parse_rejects_short_bad_magic_bad_size() {
    for len in [0usize, 16, 100, FIT_SEC_DESC_SIZE - 1] {
        let buf = vec![0u8; len];
        assert_eq!(
            HlFitSecDesc::parse(&buf),
            Err(ProtoError::BufferTooSmall {
                expected: FIT_SEC_DESC_SIZE,
                actual: len,
            }),
            "len={len}"
        );
    }
    for bad_magic in [0u32, g2cf_proto::boot_desc::FIT_SEC_MAGIC ^ 1, u32::MAX] {
        let buf = fit_buf(bad_magic, FIT_SEC_DESC_SIZE as u32);
        assert_eq!(
            HlFitSecDesc::parse(&buf),
            Err(ProtoError::InvalidMagic {
                expected: g2cf_proto::boot_desc::FIT_SEC_MAGIC,
                actual: bad_magic,
            }),
            "magic={bad_magic:#x}"
        );
    }
    for bad_size in [0u32, 3551, 3553, u32::MAX] {
        let buf = fit_buf(g2cf_proto::boot_desc::FIT_SEC_MAGIC, bad_size);
        assert_eq!(
            HlFitSecDesc::parse(&buf),
            Err(ProtoError::InvalidSize {
                expected: FIT_SEC_DESC_SIZE,
                actual: bad_size as usize,
            }),
            "desc_size={bad_size}"
        );
    }
    // Short buffer reports BufferTooSmall even with a bad magic:
    // length is checked first.
    let short_bad = fit_buf(0, 0);
    assert!(matches!(
        HlFitSecDesc::parse(&short_bad[..100]),
        Err(ProtoError::BufferTooSmall { .. })
    ));
}

fn arc_blob(kind: ArcImageKind, dccm_size: u32, hbm_size: u32) -> (ArcContainerHeader, Vec<u8>) {
    let hdr = ArcContainerHeader::new(kind, dccm_size, hbm_size);
    let total = (hdr.hbm_offset + hdr.hbm_size) as usize;
    let mut blob = vec![0u8; total];
    let mut raw = [0u8; ENGINE_ARC_CONTAINER_HDR_SIZE];
    hdr.write_to(&mut raw);
    blob[..ENGINE_ARC_CONTAINER_HDR_SIZE].copy_from_slice(&raw);
    for (i, b) in blob
        .iter_mut()
        .enumerate()
        .skip(ENGINE_ARC_CONTAINER_HDR_SIZE)
    {
        *b = (i & 0xFF) as u8;
    }
    (hdr, blob)
}

#[test]
fn arc_container_parse_roundtrip_and_wire_layout() {
    for kind in [ArcImageKind::Engine, ArcImageKind::Scheduler] {
        let (hdr, blob) = arc_blob(kind, 0x100, 0x200);
        assert_eq!(ArcContainerHeader::parse(&blob), Ok(hdr));
        assert_eq!(hdr.kind, kind);
        // Hand-counted dword layout of the 44-byte wire header.
        assert_eq!(&blob[..16], &kind.magic()[..]);
        assert_eq!(u32::from_le_bytes(blob[16..20].try_into().unwrap()), 0x1A);
        assert_eq!(u32::from_le_bytes(blob[20..24].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(blob[24..28].try_into().unwrap()), 0);
        assert_eq!(
            u32::from_le_bytes(blob[28..32].try_into().unwrap()),
            hdr.hbm_size
        );
        assert_eq!(
            u32::from_le_bytes(blob[32..36].try_into().unwrap()),
            hdr.hbm_offset
        );
        assert_eq!(
            u32::from_le_bytes(blob[36..40].try_into().unwrap()),
            hdr.dccm_size
        );
        assert_eq!(
            u32::from_le_bytes(blob[40..44].try_into().unwrap()),
            hdr.dccm_offset
        );
    }
    // The two magics decode to different kinds.
    let (eng, _) = arc_blob(ArcImageKind::Engine, 0, 0);
    let (sch, _) = arc_blob(ArcImageKind::Scheduler, 0, 0);
    assert_ne!(eng.kind, sch.kind);
}

#[test]
fn arc_container_parse_rejects_short_bad_magic_bad_version() {
    for len in [0usize, 16, ENGINE_ARC_CONTAINER_HDR_SIZE - 1] {
        assert_eq!(
            ArcContainerHeader::parse(&vec![0u8; len]),
            Err(ProtoError::BufferTooSmall {
                expected: ENGINE_ARC_CONTAINER_HDR_SIZE,
                actual: len,
            }),
            "len={len}"
        );
    }
    let (_, mut blob) = arc_blob(ArcImageKind::Engine, 0, 0);
    blob[0] ^= 0xFF; // corrupt first magic byte
    assert!(matches!(
        ArcContainerHeader::parse(&blob),
        Err(ProtoError::InvalidMagic { .. })
    ));
    // Zeroed header: magic check fires before the version check.
    assert!(matches!(
        ArcContainerHeader::parse(&[0u8; ENGINE_ARC_CONTAINER_HDR_SIZE]),
        Err(ProtoError::InvalidMagic { .. })
    ));
    for bad_ver in [0u32, 0x1B, u32::MAX] {
        let (_, mut b) = arc_blob(ArcImageKind::Scheduler, 0, 0);
        put_u32(&mut b, 16, bad_ver);
        assert_eq!(
            ArcContainerHeader::parse(&b),
            Err(ProtoError::UnsupportedVersion {
                expected: ARC_FW_INIT_CONFIG_VER,
                actual: bad_ver,
            }),
            "version={bad_ver}"
        );
    }
}

#[test]
fn arc_container_validate_sections_bounds() {
    let (hdr, blob) = arc_blob(ArcImageKind::Engine, 0x100, 0x200);
    let (dccm, hbm) = hdr.validate_sections(&blob).unwrap();
    assert_eq!(dccm.len(), 0x100);
    assert_eq!(hbm.len(), 0x200);
    assert_eq!(
        dccm,
        &blob[hdr.dccm_offset as usize..(hdr.dccm_offset + 0x100) as usize]
    );
    assert_eq!(
        hbm,
        &blob[hdr.hbm_offset as usize..(hdr.hbm_offset + 0x200) as usize]
    );
    // Truncation by even one byte reports the required length.
    let need = blob.len();
    assert_eq!(
        hdr.validate_sections(&blob[..need - 1]),
        Err(ProtoError::InvalidSize {
            expected: need,
            actual: need - 1,
        })
    );
    assert!(matches!(
        hdr.validate_sections(&[]),
        Err(ProtoError::InvalidSize { .. })
    ));
    // Zero-length sections at end-of-header validate as empty slices.
    let (empty_hdr, empty_blob) = arc_blob(ArcImageKind::Engine, 0, 0);
    let (d, h) = empty_hdr.validate_sections(&empty_blob).unwrap();
    assert!(d.is_empty() && h.is_empty());
    // Huge offset+size never wraps or panics: on a 64-bit host the
    // u32 sums fit in usize, so rejection surfaces as InvalidSize
    // demanding the (unreachable) end offset; the checked_add
    // OutOfRange path only triggers where usize is 32 bits wide.
    let mut raw = [0u8; ENGINE_ARC_CONTAINER_HDR_SIZE];
    ArcContainerHeader::new(ArcImageKind::Engine, 0, 0).write_to(&mut raw);
    let mut evil = ArcContainerHeader::parse(&raw).unwrap();
    evil.dccm_offset = u32::MAX;
    evil.dccm_size = 2;
    assert_eq!(
        evil.validate_sections(&blob),
        Err(ProtoError::InvalidSize {
            expected: u64::from(u32::MAX) as usize + 2,
            actual: blob.len(),
        })
    );
    evil.dccm_offset = 44;
    evil.dccm_size = 0;
    evil.hbm_offset = u32::MAX - 1;
    evil.hbm_size = u32::MAX;
    match evil.validate_sections(&blob) {
        Err(ProtoError::InvalidSize { expected, actual }) => {
            assert_eq!(
                expected,
                (u64::from(u32::MAX - 1) + u64::from(u32::MAX)) as usize
            );
            assert_eq!(actual, blob.len());
        }
        other => panic!("expected InvalidSize for huge hbm section, got {other:?}"),
    }
}

fn boot_ptrs_buf(magic: u32) -> [u8; 24] {
    let mut buf = [0u8; 24];
    put_u32(&mut buf, 0, 0x1111_2222); // next
    put_u32(&mut buf, 4, 0x3333_4444); // mod_ptr
    put_u32(&mut buf, 8, magic);
    put_u32(&mut buf, 12, 3); // count
    buf[16..].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
    buf
}

#[test]
fn boot_ptrs_parse_fields_and_remainder() {
    let buf = boot_ptrs_buf(HL_FW_BOOT_MAGIC);
    let (hdr, rest) = HlFwBootPtrsHeader::parse(&buf).unwrap();
    assert_eq!(hdr.next, 0x1111_2222);
    assert_eq!(hdr.mod_ptr, 0x3333_4444);
    assert_eq!(hdr.magic, HL_FW_BOOT_MAGIC);
    assert_eq!(hdr.count, 3);
    assert_eq!(rest, &[1, 2, 3, 4, 5, 6, 7, 8]);
    // Exactly 16 bytes leaves an empty remainder.
    let (_, rest16) = HlFwBootPtrsHeader::parse(&buf[..16]).unwrap();
    assert!(rest16.is_empty());
}

#[test]
fn boot_ptrs_parse_rejects_short_and_bad_magic() {
    for len in [0usize, 8, 15] {
        assert_eq!(
            HlFwBootPtrsHeader::parse(&vec![0u8; len]),
            Err(ProtoError::BufferTooSmall {
                expected: 16,
                actual: len,
            }),
            "len={len}"
        );
    }
    // Any change above the low magic byte is rejected...
    for bad in [
        0u32,
        HL_FW_BOOT_MAGIC ^ 0x100,
        HL_FW_BOOT_MAGIC ^ 0xFF00,
        u32::MAX,
    ] {
        assert_eq!(
            HlFwBootPtrsHeader::parse(&boot_ptrs_buf(bad)).map(|(h, _)| h),
            Err(ProtoError::InvalidMagic {
                expected: HL_FW_BOOT_MAGIC,
                actual: bad,
            }),
            "magic={bad:#010x}"
        );
    }
    // ...while the low byte is a wildcard (masked out before compare)
    // and is preserved verbatim in the parsed header.
    for low in [0x00u32, 0x01, 0x02, 0xFF] {
        let magic = HL_FW_BOOT_MAGIC | low;
        let (hdr, _) = HlFwBootPtrsHeader::parse(&boot_ptrs_buf(magic)).unwrap();
        assert_eq!(hdr.magic, magic);
    }
}

fn img_desc_buf(magic: u32) -> [u8; 128] {
    let mut buf = [0u8; 128];
    put_u32(&mut buf, 0, magic);
    put_u32(&mut buf, 4, 2); // desc_ver
    put_u32(&mut buf, 8, 1); // idx
    put_u32(&mut buf, 12, 0x1000); // offset[0]
    put_u32(&mut buf, 16, 0x2000); // offset[1]
    put_u32(&mut buf, 20, 0x3000); // size[0]
    put_u32(&mut buf, 24, 0x4000); // size[1]
    put_u32(&mut buf, 28, 0x1000_007F); // load_high[0]
    put_u32(&mut buf, 32, 0x1000_FFFF); // load_high[1]
    put_u32(&mut buf, 36, 0xF704_0000); // load_low[0]
    put_u32(&mut buf, 40, 0xFD10_0000); // load_low[1]
    buf[44] = 0xA0; // chksum[0] first byte
    buf[75] = 0xA1; // chksum[0] last byte
    buf[76] = 0xB0; // chksum[1] first byte
    buf[107] = 0xB1; // chksum[1] last byte
    buf
}

#[test]
fn img_desc_parse_fields_and_load_addr() {
    let desc = HlFwImgDesc::parse(&img_desc_buf(HL_FW_IMG_DESC_MAGIC | 2)).unwrap();
    assert_eq!(desc.desc_ver, 2);
    assert_eq!(desc.idx, 1);
    assert_eq!(desc.offset, [0x1000, 0x2000]);
    assert_eq!(desc.size, [0x3000, 0x4000]);
    assert_eq!(desc.load_high, [0x1000_007F, 0x1000_FFFF]);
    assert_eq!(desc.load_low, [0xF704_0000, 0xFD10_0000]);
    assert_eq!(desc.chksum[0][0], 0xA0);
    assert_eq!(desc.chksum[0][31], 0xA1);
    assert_eq!(desc.chksum[1][0], 0xB0);
    assert_eq!(desc.chksum[1][31], 0xB1);
    // load_addr(slot) = load_high[slot]<<32 | load_low[slot].
    assert_eq!(desc.load_addr(0), 0x1000_007F_F704_0000);
    assert_eq!(desc.load_addr(0), MGMT_ICCM_LOAD_ADDR);
    assert_eq!(desc.load_addr(1), 0x1000_FFFF_FD10_0000);
    // Extra trailing bytes are ignored.
    let buf = img_desc_buf(HL_FW_IMG_DESC_MAGIC);
    assert_eq!(
        HlFwImgDesc::parse(&buf).unwrap(),
        HlFwImgDesc::parse(&buf[..108]).unwrap()
    );
}

#[test]
fn img_desc_parse_rejects_short_and_bad_magic() {
    for len in [0usize, 44, 107] {
        assert_eq!(
            HlFwImgDesc::parse(&vec![0u8; len]),
            Err(ProtoError::BufferTooSmall {
                expected: 108,
                actual: len,
            }),
            "len={len}"
        );
    }
    for bad in [0u32, HL_FW_IMG_DESC_MAGIC ^ 0x100, u32::MAX] {
        assert_eq!(
            HlFwImgDesc::parse(&img_desc_buf(bad)),
            Err(ProtoError::InvalidMagic {
                expected: HL_FW_IMG_DESC_MAGIC,
                actual: bad,
            }),
            "magic={bad:#010x}"
        );
    }
    // Low magic byte carries the image type (Root/Preboot/Uboot = 0/1/2);
    // each documented value parses, as does any other low byte.
    for ty in [0u32, 1, 2] {
        assert!(HlFwImgDesc::parse(&img_desc_buf(HL_FW_IMG_DESC_MAGIC | ty)).is_ok());
    }
    // load_addr extremes: all-zero and all-ones halves.
    let mut desc = HlFwImgDesc::parse(&img_desc_buf(HL_FW_IMG_DESC_MAGIC)).unwrap();
    desc.load_high = [0, u32::MAX];
    desc.load_low = [0, u32::MAX];
    assert_eq!(desc.load_addr(0), 0);
    assert_eq!(desc.load_addr(1), u64::MAX);
}

#[test]
fn soc64_to_arc32_boot_windows_and_bounds() {
    // MGMT ICCM window: [MGMT_ICCM_LOAD_ADDR, +128 KiB) -> [0, 128 KiB).
    assert_eq!(soc64_to_arc32_boot(MGMT_ICCM_LOAD_ADDR), Ok(0));
    assert_eq!(soc64_to_arc32_boot(MGMT_ICCM_LOAD_ADDR + 1), Ok(1));
    assert_eq!(
        soc64_to_arc32_boot(MGMT_ICCM_LOAD_ADDR + u64::from(ARC_BOOT_ICCM_SIZE) - 1),
        Ok(ARC_BOOT_ICCM_SIZE - 1)
    );
    assert_eq!(
        soc64_to_arc32_boot(MGMT_ICCM_LOAD_ADDR + u64::from(ARC_BOOT_ICCM_SIZE)),
        Err(ProtoError::OutOfRange)
    );
    assert_eq!(
        soc64_to_arc32_boot(MGMT_ICCM_LOAD_ADDR - 1),
        Err(ProtoError::OutOfRange)
    );
    // The PID ICCM address is NOT accepted: only the MGMT window is.
    assert_eq!(
        soc64_to_arc32_boot(PID_ICCM_LOAD_ADDR),
        Err(ProtoError::OutOfRange)
    );

    // Scratchpad SRAM window: [SCRATCHPAD, +64 KiB) -> [0x27FE_0000, +64 KiB).
    assert_eq!(
        soc64_to_arc32_boot(SCRATCHPAD_SRAM_ADDR),
        Ok(ARC_BOOT_SP_SRAM_BASE)
    );
    assert_eq!(
        soc64_to_arc32_boot(SCRATCHPAD_SRAM_ADDR + 0x1800),
        Ok(ARC_BOOT_SP_SRAM_BASE + 0x1800)
    );
    assert_eq!(
        soc64_to_arc32_boot(SCRATCHPAD_SRAM_ADDR + SCRATCHPAD_SRAM_SIZE - 1),
        Ok(ARC_BOOT_SP_SRAM_BASE + (SCRATCHPAD_SRAM_SIZE as u32) - 1)
    );
    assert_eq!(
        soc64_to_arc32_boot(SCRATCHPAD_SRAM_ADDR + SCRATCHPAD_SRAM_SIZE),
        Err(ProtoError::OutOfRange)
    );
    assert_eq!(
        soc64_to_arc32_boot(SCRATCHPAD_SRAM_ADDR - 1),
        Err(ProtoError::OutOfRange)
    );

    // Device SRAM window: [SRAM_BASE, +48 MiB) -> [0x1100_0000, +48 MiB).
    assert_eq!(soc64_to_arc32_boot(SRAM_BASE_ADDR), Ok(ARC_BOOT_SRAM_BASE));
    assert_eq!(
        soc64_to_arc32_boot(SRAM_BASE_ADDR + 0x10_0000),
        Ok(0x1110_0000)
    );
    assert_eq!(
        soc64_to_arc32_boot(SRAM_BASE_ADDR + SRAM_SIZE - 1),
        Ok(ARC_BOOT_SRAM_BASE + (SRAM_SIZE as u32) - 1)
    );
    assert_eq!(
        soc64_to_arc32_boot(SRAM_BASE_ADDR + SRAM_SIZE),
        Err(ProtoError::OutOfRange)
    );
    assert_eq!(
        soc64_to_arc32_boot(SRAM_BASE_ADDR - 1),
        Err(ProtoError::OutOfRange)
    );

    // Everything else is out of range: zero, ARC-local addresses fed
    // back as SoC addresses, DCCM, and the DRAM base.
    assert_eq!(soc64_to_arc32_boot(0), Err(ProtoError::OutOfRange));
    assert_eq!(
        soc64_to_arc32_boot(u64::from(ARC_BOOT_DCCM_BASE)),
        Err(ProtoError::OutOfRange)
    );
    assert_eq!(
        soc64_to_arc32_boot(DRAM_PHYS_BASE),
        Err(ProtoError::OutOfRange)
    );
    assert_eq!(soc64_to_arc32_boot(u64::MAX), Err(ProtoError::OutOfRange));
}

#[test]
fn cpucp_packet_ctl_edge_cases() {
    use g2cf_proto::cpucp::{CPUCP_PACKET_FENCE_VAL, CpucpPacketId, CpucpPacketRc};
    // Fence constant agrees with the documented 0xFE8CE7A5.
    assert_eq!(CPUCP_PACKET_FENCE_VAL, 0xFE8C_E7A5);
    let mut pkt = CpucpPacket::build(CpucpPacketId::TemperatureGet, 0xDEAD_BEEF, 0x0004_0001, 7);
    assert_eq!(pkt.value_or_addr, 0xDEAD_BEEF);
    assert_eq!(pkt.opcode(), Ok(CpucpPacketId::TemperatureGet));
    assert_eq!(pkt.sensor_index(), 1);
    assert_eq!(pkt.sensor_attr(), 4);
    // Setting the return code must not disturb the opcode bits.
    pkt.set_rc(CpucpPacketRc::InvalidParams);
    assert_eq!(pkt.rc(), Ok(CpucpPacketRc::InvalidParams));
    assert_eq!(pkt.opcode(), Ok(CpucpPacketId::TemperatureGet));
    // Unassigned opcode (0) and rc (5) in a raw ctl word are rejected.
    let mut raw = CpucpPacket {
        ctl: 0,
        ..Default::default()
    };
    assert_eq!(raw.opcode(), Err(ProtoError::UnknownVariant(0)));
    raw.ctl = (5u32 << 12) | ((CpucpPacketId::Test as u32) << 16);
    assert_eq!(raw.rc(), Err(ProtoError::UnknownVariant(5)));
    assert_eq!(raw.opcode(), Ok(CpucpPacketId::Test));
}
