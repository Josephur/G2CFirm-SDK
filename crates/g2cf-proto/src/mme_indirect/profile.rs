// SPDX-License-Identifier: MIT OR Apache-2.0
//! Optional G2P1 multi-profile retained DCCM Compact table partitioning and
//! checked fast selector ABI.
//!
//! Preserves the frozen 128-byte G2M1 control block (`0x8000_2400`) and
//! optional 64-byte G2R1 report port (`0x8000_2480`).

use super::*;

/// Extra capability bit in G2M1 `ctrl.caps` on **both** MME ARCs (31 and 32).
pub const CAP_PROFILES: u32 = 1 << 10;
const PROFILE_CAPS: u32 = CAP_ALL | report::CAP_REPORTS | CAP_PROFILES;
/// Profile port magic (`"G2P1"` in little-endian).
pub const MAGIC: u32 = 0x3150_3247;
/// Profile port ABI version.
pub const ABI: u32 = 1;
/// Byte offset of [`PortV1`] inside each MME Engine ARC's 32 KiB DCCM.
pub const DCCM_OFF: u32 = 0x24C0;
/// ARC CPU address of [`PortV1`] (`0x8000_0000 + DCCM_OFF`).
pub const ARC_ADDR: u32 = 0x8000_24C0;
/// Exact encoded byte size of [`PortV1`].
pub const PORT_BYTES: usize = 64;

/// Number of addressable retained profile slots (`0..16`).
pub const SLOTS: usize = 16;
/// Total shared `COMPACT_RUNS` capacity in DCCM across all installed profiles.
pub const MAX_RUNS: u32 = COMPACT_MAX_RUNS;

/// Command/ack sequence mask (`bits [23:0]`, valid range `1..=MAX_SEQ`, no wrap).
pub const SEQ_MASK: u32 = 0x00FF_FFFF;
/// Maximum legal monotonic G2P1 command sequence number.
pub const MAX_SEQ: u32 = 0x00FF_FFFF;
/// Slot field shift (`bits [27:24]`).
pub const SLOT_SHIFT: u32 = 24;
/// Slot field mask (`0..=15`).
pub const SLOT_MASK: u32 = 0xF;
/// Opcode field shift (`bits [30:28]`).
pub const OP_SHIFT: u32 = 28;
/// Opcode field mask.
pub const OP_MASK: u32 = 0x7;
/// Bit 31 of `ack` indicates refusal; must be 0 in `cmd`.
pub const ERROR: u32 = 1 << 31;

/// Activate an installed resident profile slot and rebase the Compact cursor.
pub const OP_SELECT: u32 = 1;
/// Return to `MODE_PASSTHROUGH` + default HBM2 window while retaining installed profiles.
pub const OP_DESELECT: u32 = 2;
/// Explicitly provision a validated Compact profile into an empty DCCM slot (idle-only).
pub const OP_INSTALL: u32 = 3;
/// Explicitly evict a non-active occupied profile slot (idle-only).
pub const OP_EVICT: u32 = 4;
/// Explicitly evict all installed profiles when no profile is active (idle-only).
pub const OP_EVICT_ALL: u32 = 5;

/// `state_info` bitfield definitions (`PortV1::state_info`).
pub const ST_MASK_BITS: u32 = 0x0000_FFFF;
pub const ST_ACTIVE_SHIFT: u32 = 16;
pub const ST_ACTIVE_MASK: u32 = 0xF;
pub const ST_VALID_BIT: u32 = 1 << 20;
pub const ST_RUNS_SHIFT: u32 = 21;
pub const ST_RUNS_MASK: u32 = 0x3FF;

/// `run_range` bitfield definitions (`PortV1::run_range`).
pub const FIRST_MASK: u32 = 0xFFFF;
pub const COUNT_SHIFT: u32 = 16;

/// 64-byte G2P1 DCCM port at `0x8000_24c0` (immediately after G2R1 at `0x8000_2480`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PortV1 {
    pub magic: u32,
    pub abi_version: u32,
    pub cmd: u32,
    pub ack: u32,
    pub status: u32,
    pub state_info: u32,
    pub expected_wd_seq: u32,
    pub flags: u32,
    pub table_hbm_addr_lo: u32,
    pub table_hbm_addr_hi: u32,
    pub run_range: u32,
    pub router_hbm_off: u32,
    pub router_entries: u32,
    pub sync_sob_lbu_addr: u32,
    pub reserved: [u32; 2],
}

const _: () = {
    assert!(report::DCCM_OFF + report::PORT_BYTES as u32 == DCCM_OFF);
    assert!(DCCM_OFF as usize + PORT_BYTES <= 0x2500);
    assert!(size_of::<PortV1>() == PORT_BYTES);
    assert!(offset_of!(PortV1, magic) == 0x00);
    assert!(offset_of!(PortV1, abi_version) == 0x04);
    assert!(offset_of!(PortV1, cmd) == 0x08);
    assert!(offset_of!(PortV1, ack) == 0x0C);
    assert!(offset_of!(PortV1, status) == 0x10);
    assert!(offset_of!(PortV1, state_info) == 0x14);
    assert!(offset_of!(PortV1, expected_wd_seq) == 0x18);
    assert!(offset_of!(PortV1, flags) == 0x1C);
    assert!(offset_of!(PortV1, table_hbm_addr_lo) == 0x20);
    assert!(offset_of!(PortV1, table_hbm_addr_hi) == 0x24);
    assert!(offset_of!(PortV1, run_range) == 0x28);
    assert!(offset_of!(PortV1, router_hbm_off) == 0x2C);
    assert!(offset_of!(PortV1, router_entries) == 0x30);
    assert!(offset_of!(PortV1, sync_sob_lbu_addr) == 0x34);
    assert!(offset_of!(PortV1, reserved) == 0x38);
};

/// Decoded live summary from [`PortV1::state_info`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StateInfo {
    pub installed_mask: u16,
    pub active_slot: Option<u8>,
    pub used_runs: u16,
}

impl StateInfo {
    /// Encode into the 32-bit `PortV1::state_info` wire format.
    pub fn encode(&self) -> Result<u32, u32> {
        if u32::from(self.used_runs) > MAX_RUNS {
            return Err(FAULT_TABLE_OOB);
        }
        if (self.installed_mask == 0) != (self.used_runs == 0)
            || self.installed_mask.count_ones() > u32::from(self.used_runs)
        {
            return Err(FAULT_BAD_MODE);
        }
        let active_bits = match self.active_slot {
            Some(slot) => {
                if usize::from(slot) >= SLOTS || (self.installed_mask & (1u16 << slot)) == 0 {
                    return Err(FAULT_BAD_MODE);
                }
                ((u32::from(slot) & ST_ACTIVE_MASK) << ST_ACTIVE_SHIFT) | ST_VALID_BIT
            }
            None => 0,
        };
        Ok(u32::from(self.installed_mask)
            | active_bits
            | ((u32::from(self.used_runs) & ST_RUNS_MASK) << ST_RUNS_SHIFT))
    }

    /// Decode and validate a raw 32-bit `PortV1::state_info` word.
    pub fn decode(raw: u32) -> Result<Self, u32> {
        if (raw & ERROR) != 0 {
            return Err(FAULT_BAD_MODE);
        }
        let installed_mask = (raw & ST_MASK_BITS) as u16;
        let active_valid = (raw & ST_VALID_BIT) != 0;
        let active_raw = ((raw >> ST_ACTIVE_SHIFT) & ST_ACTIVE_MASK) as u8;
        let used_runs = ((raw >> ST_RUNS_SHIFT) & ST_RUNS_MASK) as u16;
        if u32::from(used_runs) > MAX_RUNS {
            return Err(FAULT_TABLE_OOB);
        }
        if !active_valid && active_raw != 0 {
            return Err(FAULT_BAD_MODE);
        }
        let active_slot = if active_valid {
            if (installed_mask & (1u16 << active_raw)) == 0 {
                return Err(FAULT_BAD_MODE);
            }
            Some(active_raw)
        } else {
            None
        };
        if installed_mask == 0 && used_runs != 0 {
            return Err(FAULT_BAD_MODE);
        }
        if installed_mask.count_ones() > u32::from(used_runs) {
            return Err(FAULT_BAD_MODE);
        }
        Ok(Self {
            installed_mask,
            active_slot,
            used_runs,
        })
    }
}

/// Caller-supplied metadata for one retained Compact Mode 3 profile slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProfileSlot {
    pub flags: u32,
    pub table_hbm_addr_lo: u32,
    pub table_hbm_addr_hi: u32,
    pub router_hbm_off: u32,
    pub router_entries: u32,
    pub sync_sob_lbu_addr: u32,
    pub first_run: u16,
    pub run_count: u16,
}

impl ProfileSlot {
    /// Construct from a validated Compact Mode 3 [`G2cfMmeCtrlV1`] configuration
    /// and a caller-chosen DCCM `first_run` offset.
    pub fn from_compact_ctrl(cfg: &G2cfMmeCtrlV1, first_run: u16) -> Result<Self, u32> {
        if cfg.mode != MODE_BUCKET_V2
            || (cfg.flags & CTRL_FLAG_COMPACT_BUCKETS) == 0
            || cfg.wd_seq_end != 0
        {
            return Err(FAULT_BAD_MODE);
        }
        if cfg.table_entries == 0 || cfg.table_entries > MAX_RUNS {
            return Err(FAULT_TABLE_OOB);
        }
        Ok(Self {
            flags: cfg.flags,
            table_hbm_addr_lo: cfg.table_hbm_addr_lo,
            table_hbm_addr_hi: cfg.table_hbm_addr_hi,
            router_hbm_off: cfg.router_hbm_off,
            router_entries: cfg.router_entries,
            sync_sob_lbu_addr: cfg.sync_sob_lbu_addr,
            first_run,
            run_count: cfg.table_entries as u16,
        })
    }

    /// Encode `(first_run, run_count)` into `PortV1::run_range`.
    pub fn run_range(&self) -> Result<u32, u32> {
        encode_run_range(self.first_run, self.run_count)
    }

    /// Expected `AUX_HBM2_MSB` for this profile's table and route window.
    pub const fn win_msb(&self) -> u32 {
        self.table_hbm_addr_hi
    }

    /// Expected `AUX_HBM2_LSB` for this profile's table and route window.
    pub const fn win_lsb(&self) -> u32 {
        (self.table_hbm_addr_lo >> 28) & 0xF
    }

    /// Expected `[win_msb, win_lsb, win_ofs]` triple when this profile is active.
    pub const fn window(&self) -> [u32; 3] {
        [self.win_msb(), self.win_lsb(), 0]
    }

    /// Expected mirrored [`G2cfMmeCtrlV1`] fields after `OP_SELECT` activates
    /// this profile at `wd_seq_start` while preserving `cfg_seq`.
    pub fn to_ctrl_v1(&self, cfg_seq: u32, wd_seq_start: u32) -> G2cfMmeCtrlV1 {
        G2cfMmeCtrlV1 {
            cfg_seq,
            mode: MODE_BUCKET_V2,
            flags: self.flags,
            table_hbm_addr_lo: self.table_hbm_addr_lo,
            table_hbm_addr_hi: self.table_hbm_addr_hi,
            table_entries: u32::from(self.run_count),
            router_hbm_off: self.router_hbm_off,
            router_entries: self.router_entries,
            wd_seq_start,
            wd_seq_end: 0,
            sync_sob_lbu_addr: self.sync_sob_lbu_addr,
            ..Default::default()
        }
    }
}

/// Encode `(op, slot, seq)` into a valid 32-bit `PortV1::cmd` word.
pub fn encode_cmd(op: u32, slot: u32, seq: u32) -> Result<u32, u32> {
    if !(1..=MAX_SEQ).contains(&seq)
        || slot >= SLOTS as u32
        || !(OP_SELECT..=OP_EVICT_ALL).contains(&op)
        || (matches!(op, OP_DESELECT | OP_EVICT_ALL) && slot != 0)
    {
        return Err(FAULT_BAD_MODE);
    }
    Ok((op << OP_SHIFT) | (slot << SLOT_SHIFT) | seq)
}

/// Decode and validate a `PortV1::cmd` word against the previous completed sequence.
/// Returns `(op, slot, seq)` on success.
pub fn decode_cmd(cmd: u32, prev_seq: u32) -> Result<(u32, u32, u32), u32> {
    if (cmd & ERROR) != 0 {
        return Err(FAULT_BAD_MODE);
    }
    let seq = cmd & SEQ_MASK;
    let slot = (cmd >> SLOT_SHIFT) & SLOT_MASK;
    let op = (cmd >> OP_SHIFT) & OP_MASK;
    if seq == 0 || prev_seq >= MAX_SEQ || seq != prev_seq + 1 {
        return Err(FAULT_BAD_MODE);
    }
    if !(OP_SELECT..=OP_EVICT_ALL).contains(&op) {
        return Err(FAULT_BAD_MODE);
    }
    if matches!(op, OP_DESELECT | OP_EVICT_ALL) && slot != 0 {
        return Err(FAULT_BAD_MODE);
    }
    Ok((op, slot, seq))
}

/// Verify a firmware `PortV1::ack` word against the published `cmd`.
/// Rejects bit 31 refusals and any stale or mismatched acknowledgement.
pub fn check_ack(cmd: u32, ack: u32) -> Result<(), u32> {
    if (cmd & ERROR) != 0 || (ack & ERROR) != 0 || ack != cmd {
        return Err(FAULT_BAD_MODE);
    }
    Ok(())
}

/// Encode `(first_run, run_count)` into `PortV1::run_range`, checking `[0, 512]` bounds.
pub fn encode_run_range(first_run: u16, run_count: u16) -> Result<u32, u32> {
    let first = u32::from(first_run);
    let count = u32::from(run_count);
    if count == 0 || count > MAX_RUNS || first >= MAX_RUNS || count > MAX_RUNS - first {
        return Err(FAULT_TABLE_OOB);
    }
    Ok(first | (count << COUNT_SHIFT))
}

/// Decode and bounds-check `PortV1::run_range` -> `(first_run, run_count)`.
pub fn decode_run_range(raw: u32) -> Result<(u16, u16), u32> {
    let first = (raw & FIRST_MASK) as u16;
    let count = (raw >> COUNT_SHIFT) as u16;
    encode_run_range(first, count)?;
    Ok((first, count))
}

/// Compute the checked rebased `wd_seq_start` on `OP_SELECT` and bound `u32` wrap.
/// Matches firmware `profile_select_rebase()` identically.
/// An allocation-only reset requires an already-zero cursor. For arbitrary
/// switches use no reset or reset on ECB dispatch. Check room for each
/// subsequent unreset replay, including those without a new selector request.
pub fn select_rebase(flags: u32, cur_wd_seq: u32, router_entries: u32) -> Result<u32, u32> {
    if (flags & CTRL_FLAG_RESET_ON_DISPATCH_ECB) != 0 {
        return Ok(0);
    }
    if (flags & CTRL_FLAG_RESET_ON_ALLOC_BARRIER) != 0 {
        return if cur_wd_seq == 0 {
            Ok(0)
        } else {
            Err(FAULT_BAD_MODE)
        };
    }
    if router_entries == 0 || u32::MAX - cur_wd_seq < router_entries {
        return Err(FAULT_TABLE_OOB);
    }
    Ok(cur_wd_seq)
}

/// Require both live MME ARCs (31 and 32) to advertise Compact Mode 3, G2R1 reports,
/// and G2P1 profiles with identical capability masks and clean runtime state.
pub fn validate_profile_pair(cores: &[G2cfMmeCtrlV1; 2]) -> Result<(), u32> {
    validate_compact_pair(cores)?;
    if cores[0].caps != cores[1].caps || cores[0].cfg_seq != cores[1].cfg_seq {
        return Err(FAULT_BAD_MODE);
    }
    let need = report::CAP_REPORTS | CAP_PROFILES;
    if cores.iter().any(|c| (c.caps & need) != need) {
        return Err(FAULT_BAD_MODE);
    }
    Ok(())
}

impl PortV1 {
    /// Decode 16 aligned little-endian words read from DCCM `0x8000_24c0..0x8000_2500`.
    pub fn from_words(w: [u32; PORT_BYTES / 4]) -> Self {
        Self {
            magic: w[0],
            abi_version: w[1],
            cmd: w[2],
            ack: w[3],
            status: w[4],
            state_info: w[5],
            expected_wd_seq: w[6],
            flags: w[7],
            table_hbm_addr_lo: w[8],
            table_hbm_addr_hi: w[9],
            run_range: w[10],
            router_hbm_off: w[11],
            router_entries: w[12],
            sync_sob_lbu_addr: w[13],
            reserved: [w[14], w[15]],
        }
    }

    /// Encode into 16 little-endian words.
    pub const fn to_words(&self) -> [u32; PORT_BYTES / 4] {
        [
            self.magic,
            self.abi_version,
            self.cmd,
            self.ack,
            self.status,
            self.state_info,
            self.expected_wd_seq,
            self.flags,
            self.table_hbm_addr_lo,
            self.table_hbm_addr_hi,
            self.run_range,
            self.router_hbm_off,
            self.router_entries,
            self.sync_sob_lbu_addr,
            self.reserved[0],
            self.reserved[1],
        ]
    }

    pub fn to_le_bytes(&self) -> [u8; PORT_BYTES] {
        let mut out = [0u8; PORT_BYTES];
        for (i, w) in self.to_words().into_iter().enumerate() {
            write_u32_le(&mut out, i * 4, w);
        }
        out
    }

    pub fn from_le_bytes(src: &[u8]) -> Result<Self, ProtoError> {
        if src.len() < PORT_BYTES {
            return Err(ProtoError::BufferTooSmall {
                expected: PORT_BYTES,
                actual: src.len(),
            });
        }
        Ok(Self::from_words(core::array::from_fn(|i| {
            read_u32_le(src, i * 4)
        })))
    }

    /// Validate a freshly booted G2P1 port before any commands have been issued.
    pub fn validate_fresh_idle(&self) -> Result<(), u32> {
        self.validate_idle(0, StateInfo::default())
    }

    /// Validate an idle G2P1 port against the expected last completed `cmd`
    /// word and expected [`StateInfo`].
    pub fn validate_idle(&self, expected_cmd: u32, expected_state: StateInfo) -> Result<(), u32> {
        if self.magic != MAGIC
            || self.abi_version != ABI
            || self.cmd != expected_cmd
            || self.ack != expected_cmd
            || (self.ack & ERROR) != 0
            || self.status != FAULT_NONE
            || self.reserved != [0, 0]
        {
            return Err(FAULT_BAD_MODE);
        }
        let want_state = expected_state.encode()?;
        if self.state_info != want_state {
            return Err(FAULT_BAD_MODE);
        }
        Ok(())
    }
}

/// Pure `#![no_std]` host-side shadow model of the 16-slot retained DCCM
/// profile table, enforcing identical admission, non-overlap, explicit
/// eviction, wrap bounds, and sequence monotonicity rules as the ARC firmware.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ProfileTable {
    slots: [Option<ProfileSlot>; SLOTS],
    installed_mask: u16,
    active_slot: Option<u8>,
    used_runs: u16,
    last_seq: u32,
}

impl ProfileTable {
    pub const fn new() -> Self {
        Self {
            slots: [None; SLOTS],
            installed_mask: 0,
            active_slot: None,
            used_runs: 0,
            last_seq: 0,
        }
    }

    pub const fn installed_mask(&self) -> u16 {
        self.installed_mask
    }

    pub const fn active_slot(&self) -> Option<u8> {
        self.active_slot
    }

    pub const fn used_runs(&self) -> u16 {
        self.used_runs
    }

    pub const fn last_seq(&self) -> u32 {
        self.last_seq
    }

    pub fn slot(&self, idx: u8) -> Option<&ProfileSlot> {
        self.slots.get(usize::from(idx)).and_then(Option::as_ref)
    }

    pub const fn state_info(&self) -> StateInfo {
        StateInfo {
            installed_mask: self.installed_mask,
            active_slot: self.active_slot,
            used_runs: self.used_runs,
        }
    }

    pub fn state_info_word(&self) -> u32 {
        self.state_info()
            .encode()
            .expect("ProfileTable maintains valid StateInfo invariants")
    }

    /// Find the lowest free contiguous DCCM slice of `run_count` runs in `[0, 512)`.
    pub fn find_free_runs(&self, run_count: u16) -> Option<u16> {
        if run_count == 0 || u32::from(run_count) > MAX_RUNS {
            return None;
        }
        let mut candidate = 0u32;
        let need = u32::from(run_count);
        while candidate + need <= MAX_RUNS {
            let mut next = None;
            for s in self.slots.iter().flatten() {
                let sf = u32::from(s.first_run);
                let se = sf + u32::from(s.run_count);
                if candidate < se && sf < candidate + need {
                    next = Some(match next {
                        Some(cur) if cur > se => cur,
                        _ => se,
                    });
                }
            }
            match next {
                Some(jump) => candidate = jump,
                None => return Some(candidate as u16),
            }
        }
        None
    }

    /// Find the lowest unoccupied slot index in `0..16`.
    pub fn find_free_slot(&self) -> Option<u8> {
        (0..SLOTS as u8).find(|&i| (self.installed_mask & (1u16 << i)) == 0)
    }

    /// Validate all `OP_INSTALL` parameters, HBM spans, DCCM non-overlap, and run
    /// records before issuing MMIO to the ARCs.
    pub fn validate_install(
        &self,
        slot: u8,
        desc: &ProfileSlot,
        runs: &[G2cfMmeCompactRun],
    ) -> Result<(), u32> {
        self.validate_install_with_caps(slot, desc, runs, PROFILE_CAPS)
    }

    /// Check an install with the common capabilities of both live MME ARCs.
    pub fn validate_install_with_caps(
        &self,
        slot: u8,
        desc: &ProfileSlot,
        runs: &[G2cfMmeCompactRun],
        caps: u32,
    ) -> Result<(), u32> {
        if caps & PROFILE_CAPS != PROFILE_CAPS
            || usize::from(slot) >= SLOTS
            || (self.installed_mask & (1u16 << slot)) != 0
        {
            return Err(FAULT_BAD_MODE);
        }
        if (desc.flags & CTRL_FLAG_COMPACT_BUCKETS) == 0
            || (desc.flags & !(0x1F | CTRL_FLAG_COMPACT_BUCKETS | CTRL_FLAG_COMPACT_EARLY_END)) != 0
            || (desc.flags & CTRL_FLAG_COMPACT_EARLY_END != 0 && caps & CAP_COMPACT_EARLY_END == 0)
        {
            return Err(FAULT_BAD_MODE);
        }
        if !is_valid_user_hbm_va(u64::from(desc.table_hbm_addr_hi) << 32) {
            return Err(FAULT_BAD_HBM_PREFIX);
        }
        self.check_partition(desc)?;
        if runs.len() != usize::from(desc.run_count) {
            return Err(FAULT_TABLE_OOB);
        }
        // Reuse the frozen G2M1 Compact Mode 3 window/alignment/non-alias/SOB checks.
        let ctrl = desc.to_ctrl_v1(0, 0);
        validate_ctrl_config(&ctrl)?;
        validate_compact_runs_with_caps(runs, desc.router_entries, caps)?;
        Ok(())
    }

    fn check_partition(&self, desc: &ProfileSlot) -> Result<(), u32> {
        if u32::from(self.used_runs) + u32::from(desc.run_count) > MAX_RUNS
            || u32::from(desc.run_count) > desc.router_entries
        {
            return Err(FAULT_TABLE_OOB);
        }
        desc.run_range()?;
        let first = u32::from(desc.first_run);
        let end = first + u32::from(desc.run_count);
        for existing in self.slots.iter().flatten() {
            let ef = u32::from(existing.first_run);
            let ee = ef + u32::from(existing.run_count);
            if first < ee && ef < end {
                return Err(FAULT_TABLE_OOB);
            }
        }
        Ok(())
    }

    /// Allocate the next monotonic command word for `OP_INSTALL` after full validation.
    pub fn prepare_install(
        &self,
        slot: u8,
        desc: &ProfileSlot,
        runs: &[G2cfMmeCompactRun],
    ) -> Result<u32, u32> {
        self.prepare_install_with_caps(slot, desc, runs, PROFILE_CAPS)
    }

    /// Prepare a profile install using the live pair's common capabilities.
    pub fn prepare_install_with_caps(
        &self,
        slot: u8,
        desc: &ProfileSlot,
        runs: &[G2cfMmeCompactRun],
        caps: u32,
    ) -> Result<u32, u32> {
        self.validate_install_with_caps(slot, desc, runs, caps)?;
        let seq = self.last_seq.checked_add(1).ok_or(FAULT_BAD_MODE)?;
        encode_cmd(OP_INSTALL, u32::from(slot), seq)
    }

    /// Commit an acknowledged `OP_INSTALL` into the shadow table.
    pub fn commit_install(&mut self, slot: u8, desc: ProfileSlot, seq: u32) -> Result<(), u32> {
        if usize::from(slot) >= SLOTS
            || (self.installed_mask & (1u16 << slot)) != 0
            || seq != self.last_seq + 1
            || seq > MAX_SEQ
        {
            return Err(FAULT_BAD_MODE);
        }
        self.check_partition(&desc)?;
        self.slots[usize::from(slot)] = Some(desc);
        self.installed_mask |= 1u16 << slot;
        self.used_runs += desc.run_count;
        self.last_seq = seq;
        Ok(())
    }

    /// Validate `OP_SELECT(slot)` at `cur_wd_seq`, returning `(cmd, rebased_wd_seq_start)`.
    pub fn prepare_select(&self, slot: u8, cur_wd_seq: u32) -> Result<(u32, u32), u32> {
        let desc = self.slot(slot).ok_or(FAULT_BAD_MODE)?;
        let seq_start = select_rebase(desc.flags, cur_wd_seq, desc.router_entries)?;
        let seq = self.last_seq.checked_add(1).ok_or(FAULT_BAD_MODE)?;
        let cmd = encode_cmd(OP_SELECT, u32::from(slot), seq)?;
        Ok((cmd, seq_start))
    }

    /// Commit an acknowledged `OP_SELECT(slot)`.
    pub fn commit_select(&mut self, slot: u8, seq: u32) -> Result<(), u32> {
        if self.slot(slot).is_none() || seq != self.last_seq + 1 || seq > MAX_SEQ {
            return Err(FAULT_BAD_MODE);
        }
        self.active_slot = Some(slot);
        self.last_seq = seq;
        Ok(())
    }

    /// Prepare `OP_DESELECT` command word.
    pub fn prepare_deselect(&self) -> Result<u32, u32> {
        let seq = self.last_seq.checked_add(1).ok_or(FAULT_BAD_MODE)?;
        encode_cmd(OP_DESELECT, 0, seq)
    }

    /// Commit an acknowledged `OP_DESELECT`.
    pub fn commit_deselect(&mut self, seq: u32) -> Result<(), u32> {
        if seq != self.last_seq + 1 || seq > MAX_SEQ {
            return Err(FAULT_BAD_MODE);
        }
        self.active_slot = None;
        self.last_seq = seq;
        Ok(())
    }

    /// Validate `OP_EVICT(slot)` (must be occupied and NOT active).
    pub fn prepare_evict(&self, slot: u8) -> Result<u32, u32> {
        if self.slot(slot).is_none() || self.active_slot == Some(slot) {
            return Err(FAULT_BAD_MODE);
        }
        let seq = self.last_seq.checked_add(1).ok_or(FAULT_BAD_MODE)?;
        encode_cmd(OP_EVICT, u32::from(slot), seq)
    }

    /// Commit an acknowledged `OP_EVICT(slot)`.
    pub fn commit_evict(&mut self, slot: u8, seq: u32) -> Result<(), u32> {
        let desc = self.slot(slot).copied().ok_or(FAULT_BAD_MODE)?;
        if self.active_slot == Some(slot) || seq != self.last_seq + 1 || seq > MAX_SEQ {
            return Err(FAULT_BAD_MODE);
        }
        self.slots[usize::from(slot)] = None;
        self.installed_mask &= !(1u16 << slot);
        self.used_runs -= desc.run_count;
        self.last_seq = seq;
        Ok(())
    }

    /// Validate `OP_EVICT_ALL` (requires no active profile).
    pub fn prepare_evict_all(&self) -> Result<u32, u32> {
        if self.active_slot.is_some() {
            return Err(FAULT_BAD_MODE);
        }
        let seq = self.last_seq.checked_add(1).ok_or(FAULT_BAD_MODE)?;
        encode_cmd(OP_EVICT_ALL, 0, seq)
    }

    /// Commit an acknowledged `OP_EVICT_ALL`.
    pub fn commit_evict_all(&mut self, seq: u32) -> Result<(), u32> {
        if self.active_slot.is_some() || seq != self.last_seq + 1 || seq > MAX_SEQ {
            return Err(FAULT_BAD_MODE);
        }
        self.slots = [None; SLOTS];
        self.installed_mask = 0;
        self.used_runs = 0;
        self.last_seq = seq;
        Ok(())
    }

    /// Reflect an explicit `G2M1` `MODE_PASSTHROUGH` publication (retains installed slots).
    pub fn on_g2m1_passthrough(&mut self) {
        self.active_slot = None;
    }

    /// Reflect a legacy `G2M1` single-table Compact publication (evicts all slots).
    pub fn on_g2m1_compact(&mut self) {
        self.slots = [None; SLOTS];
        self.installed_mask = 0;
        self.active_slot = None;
        self.used_runs = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = (G2CF_HBM_VA_PREFIX_VAL as u64) << 32;

    fn sample_run(end: u32) -> G2cfMmeCompactRun {
        G2cfMmeCompactRun {
            b: [BASE + 0x1000_0000, BASE + 0x2000_0000],
            end,
            count: 4,
            stride_bytes: 0x8000,
            k: 64,
            n: 128,
            max_rows: 8,
            flags: 0,
            fp8_bias: 0,
            reserved: [0; 4],
        }
    }

    fn sample_slot(first_run: u16, run_count: u16, rtr_off: u32, rtr_entries: u32) -> ProfileSlot {
        ProfileSlot {
            flags: CTRL_FLAG_COMPACT_BUCKETS | CTRL_FLAG_WAIT_VIRT_TPC_SOB,
            table_hbm_addr_lo: 0x0100_0000 + u32::from(first_run) * 64,
            table_hbm_addr_hi: G2CF_HBM_VA_PREFIX_VAL,
            router_hbm_off: rtr_off,
            router_entries: rtr_entries,
            sync_sob_lbu_addr: 0,
            first_run,
            run_count,
        }
    }

    fn cores_with_caps(caps: u32) -> [G2cfMmeCtrlV1; 2] {
        core::array::from_fn(|i| G2cfMmeCtrlV1 {
            magic: G2CF_MME_MAGIC,
            abi_version: 1,
            caps,
            state: STATE_RUN,
            arc_num: G2CF_MME_ARC_NUM_ENG0 + i as u32,
            engine_index: i as u32,
            ..Default::default()
        })
    }

    #[test]
    fn retained_sram_install_requires_reports_profiles_and_both_extensions() {
        let caps = PROFILE_CAPS | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES;
        let table = ProfileTable::new();
        let run = G2cfMmeCompactRun {
            b: [crate::mem_map::SRAM_BASE_ADDR; 2],
            flags: COMPACT_PITCHED,
            reserved: [66, 131, 140, 0],
            ..sample_run(1)
        };
        let slot = sample_slot(0, 1, 0x0300_0000, 1);
        let prepare = |mask| table.prepare_install_with_caps(0, &slot, &[run], mask);
        assert_eq!(caps, 0x1fff);
        assert_eq!(validate_profile_pair(&cores_with_caps(caps)), Ok(()));
        assert_eq!(prepare(caps), encode_cmd(OP_INSTALL, 0, 1));
        assert!(table.prepare_install(0, &slot, &[run]).is_err());
        for bit in [
            CAP_COMPACT_SRAM_B,
            CAP_COMPACT_PITCHES,
            CAP_PROFILES,
            report::CAP_REPORTS,
        ] {
            let mut pair = cores_with_caps(caps);
            pair[1].caps &= !bit;
            assert_eq!(validate_profile_pair(&pair), Err(FAULT_BAD_MODE));
            assert!(prepare(caps & !bit).is_err());
        }
        // A profile keeps the early end only on an image that offers it.
        let early = ProfileSlot {
            flags: slot.flags | CTRL_FLAG_COMPACT_EARLY_END,
            ..slot
        };
        let prepare = |mask| table.prepare_install_with_caps(0, &early, &[run], mask);
        assert_eq!(prepare(caps), Err(FAULT_BAD_MODE));
        assert_eq!(
            prepare(caps | CAP_COMPACT_EARLY_END),
            encode_cmd(OP_INSTALL, 0, 1)
        );
        let undefined = ProfileSlot {
            flags: slot.flags | CTRL_FLAG_COMPACT_EARLY_END << 1,
            ..slot
        };
        assert_eq!(
            table.prepare_install_with_caps(0, &undefined, &[run], caps | CAP_COMPACT_EARLY_END),
            Err(FAULT_BAD_MODE)
        );
    }

    #[test]
    fn pair_validation_requires_both_arcs_with_reports_and_profiles() {
        let good = cores_with_caps(CAP_ALL | report::CAP_REPORTS | CAP_PROFILES);
        assert_eq!(validate_profile_pair(&good), Ok(()));
        for caps in [
            CAP_V2,
            CAP_ALL,
            CAP_ALL | report::CAP_REPORTS,
            CAP_ALL | CAP_PROFILES,
        ] {
            let bad = cores_with_caps(caps);
            assert_eq!(validate_profile_pair(&bad), Err(FAULT_BAD_MODE));
        }
        let mut asym = good;
        asym[1].caps &= !CAP_PROFILES;
        assert_eq!(validate_profile_pair(&asym), Err(FAULT_BAD_MODE));
    }

    #[test]
    fn port_roundtrip_and_state_info_checks() {
        let mut port = PortV1 {
            magic: MAGIC,
            abi_version: ABI,
            ..Default::default()
        };
        assert_eq!(port.validate_fresh_idle(), Ok(()));
        let bytes = port.to_le_bytes();
        assert_eq!(PortV1::from_le_bytes(&bytes), Ok(port));
        assert!(PortV1::from_le_bytes(&bytes[..63]).is_err());

        let st = StateInfo {
            installed_mask: 0x000F,
            active_slot: Some(3),
            used_runs: 512,
        };
        let word = st.encode().unwrap();
        assert_eq!(StateInfo::decode(word), Ok(st));
        assert!(StateInfo::decode(word | ERROR).is_err());
        // Active bit clear with nonzero active_slot is rejected.
        assert!(StateInfo::decode(0x000F | (2 << ST_ACTIVE_SHIFT) | (4 << ST_RUNS_SHIFT)).is_err());
        // Active slot not in installed_mask is rejected.
        assert!(
            StateInfo::decode(
                0x0001 | (1 << ST_ACTIVE_SHIFT) | ST_VALID_BIT | (4 << ST_RUNS_SHIFT)
            )
            .is_err()
        );
        // Exceeding 512 runs is rejected.
        assert!(StateInfo::decode(0x0001 | (513 << ST_RUNS_SHIFT)).is_err());

        // Reserved word nonzero fails idle validation.
        port.reserved[1] = 1;
        assert_eq!(port.validate_fresh_idle(), Err(FAULT_BAD_MODE));
    }

    #[test]
    fn cmd_ack_and_monotonic_sequence_boundaries() {
        let cmd = encode_cmd(OP_SELECT, 15, 1).unwrap();
        assert_eq!(decode_cmd(cmd, 0), Ok((OP_SELECT, 15, 1)));
        assert_eq!(check_ack(cmd, cmd), Ok(()));
        assert_eq!(check_ack(cmd, cmd | ERROR), Err(FAULT_BAD_MODE));
        assert_eq!(check_ack(cmd, cmd ^ 1), Err(FAULT_BAD_MODE));
        // Stale, skipped, zero, wrapped, bit-31, invalid op, nonzero slot on DESELECT/EVICT_ALL
        assert_eq!(decode_cmd(cmd, 1), Err(FAULT_BAD_MODE));
        assert_eq!(decode_cmd(cmd | ERROR, 0), Err(FAULT_BAD_MODE));
        assert_eq!(encode_cmd(0, 0, 1), Err(FAULT_BAD_MODE));
        assert_eq!(encode_cmd(6, 0, 1), Err(FAULT_BAD_MODE));
        assert_eq!(encode_cmd(OP_SELECT, 16, 1), Err(FAULT_BAD_MODE));
        assert_eq!(encode_cmd(OP_SELECT, 0, 0), Err(FAULT_BAD_MODE));
        assert_eq!(encode_cmd(OP_SELECT, 0, MAX_SEQ + 1), Err(FAULT_BAD_MODE));
        assert_eq!(encode_cmd(OP_DESELECT, 1, 1), Err(FAULT_BAD_MODE));
        assert_eq!(encode_cmd(OP_EVICT_ALL, 1, 1), Err(FAULT_BAD_MODE));
        let max_cmd = encode_cmd(OP_DESELECT, 0, MAX_SEQ).unwrap();
        assert_eq!(
            decode_cmd(max_cmd, MAX_SEQ - 1),
            Ok((OP_DESELECT, 0, MAX_SEQ))
        );
        assert_eq!(
            decode_cmd(encode_cmd(OP_DESELECT, 0, 1).unwrap(), MAX_SEQ),
            Err(FAULT_BAD_MODE)
        );
    }

    #[test]
    fn select_rebase_bounds_wrap_and_respects_reset_flags() {
        let f_multi = CTRL_FLAG_COMPACT_BUCKETS | CTRL_FLAG_WAIT_VIRT_TPC_SOB;
        assert_eq!(select_rebase(f_multi, 0, 17), Ok(0));
        assert_eq!(select_rebase(f_multi, 17, 18), Ok(17));
        assert_eq!(select_rebase(f_multi, u32::MAX - 18, 18), Ok(u32::MAX - 18));
        assert_eq!(
            select_rebase(f_multi, u32::MAX - 17, 18),
            Err(FAULT_TABLE_OOB)
        );
        assert_eq!(select_rebase(f_multi, u32::MAX, 1), Err(FAULT_TABLE_OOB));

        // RESET_ON_DISPATCH_ECB always rebases to 0.
        assert_eq!(
            select_rebase(f_multi | CTRL_FLAG_RESET_ON_DISPATCH_ECB, u32::MAX, 18),
            Ok(0)
        );
        // RESET_ON_ALLOC_BARRIER alone requires cur_wd_seq == 0.
        assert_eq!(
            select_rebase(f_multi | CTRL_FLAG_RESET_ON_ALLOC_BARRIER, 0, 18),
            Ok(0)
        );
        assert_eq!(
            select_rebase(f_multi | CTRL_FLAG_RESET_ON_ALLOC_BARRIER, 1, 18),
            Err(FAULT_BAD_MODE)
        );
    }

    #[test]
    fn multi_profile_partitioning_non_overlap_eviction_and_g2m1_interaction() {
        let mut table = ProfileTable::new();
        // Install 4 profiles partitioning all 512 runs: [0..128), [128..256), [256..384), [384..512).
        for slot in 0..4u8 {
            let first = u16::from(slot) * 128;
            let count = 128u16;
            assert_eq!(table.find_free_slot(), Some(slot));
            assert_eq!(table.find_free_runs(count), Some(first));
            let rtr_entries = 128 + u32::from(slot);
            let runs: [G2cfMmeCompactRun; 128] = core::array::from_fn(|i| {
                let end = if i == 127 { rtr_entries } else { i as u32 + 1 };
                sample_run(end)
            });
            let desc = sample_slot(
                first,
                count,
                0x0200_0000 + u32::from(slot) * 0x1000,
                rtr_entries,
            );
            let cmd = table.prepare_install(slot, &desc, &runs).unwrap();
            let (op, s, seq) = decode_cmd(cmd, table.last_seq()).unwrap();
            assert_eq!((op, s), (OP_INSTALL, u32::from(slot)));
            table.commit_install(slot, desc, seq).unwrap();
            // Verify mirrored G2M1 ctrl passes standard validate_ctrl_config.
            assert!(validate_ctrl_config(&desc.to_ctrl_v1(0, 17)).is_ok());
        }
        assert_eq!(table.used_runs(), 512);
        assert_eq!(table.installed_mask(), 0x000F);
        assert_eq!(table.find_free_runs(1), None);

        // Reject overlapping slice in a free slot (slot 4) and reject occupied slot 0.
        let one_run = [sample_run(1)];
        let overlap = sample_slot(511, 1, 0x0300_0000, 1);
        assert_eq!(
            table.validate_install(4, &overlap, &one_run),
            Err(FAULT_TABLE_OOB)
        );
        let dup_slot = sample_slot(0, 1, 0x0300_0000, 1);
        assert_eq!(
            table.validate_install(0, &dup_slot, &one_run),
            Err(FAULT_BAD_MODE)
        );

        // Select slot 2 at wd_seq = 35, cannot evict active slot 2 or evict_all.
        let (sel_cmd, start) = table.prepare_select(2, 35).unwrap();
        assert_eq!(start, 35);
        table.commit_select(2, sel_cmd & SEQ_MASK).unwrap();
        assert_eq!(table.prepare_evict(2), Err(FAULT_BAD_MODE));
        assert_eq!(table.prepare_evict_all(), Err(FAULT_BAD_MODE));

        // Evict non-active slot 1, then re-provision slot 1 into its freed slice [128..256).
        let ev_cmd = table.prepare_evict(1).unwrap();
        table.commit_evict(1, ev_cmd & SEQ_MASK).unwrap();
        assert_eq!(table.used_runs(), 384);
        assert_eq!(table.find_free_slot(), Some(1));
        assert_eq!(table.find_free_runs(128), Some(128));
        assert_eq!(table.find_free_runs(129), None);
        // Partial overlap with slot 2's [256..384) must fail.
        let bad_edge = sample_slot(255, 2, 0x0300_0000, 2);
        let two_runs = [sample_run(1), sample_run(2)];
        assert_eq!(
            table.validate_install(1, &bad_edge, &two_runs),
            Err(FAULT_TABLE_OOB)
        );
        // Exact non-overlapping slice [128..130) succeeds.
        let good_re = sample_slot(128, 2, 0x0300_0000, 2);
        let cmd = table.prepare_install(1, &good_re, &two_runs).unwrap();
        table.commit_install(1, good_re, cmd & SEQ_MASK).unwrap();
        assert_eq!(table.used_runs(), 386);

        // Deselect retains all installed profiles; G2M1 passthrough retains; G2M1 compact clears.
        let de_cmd = table.prepare_deselect().unwrap();
        table.commit_deselect(de_cmd & SEQ_MASK).unwrap();
        assert_eq!(table.active_slot(), None);
        assert_eq!(table.installed_mask(), 0x000F);

        let (re_sel, start2) = table.prepare_select(1, 99).unwrap();
        assert_eq!(start2, 99);
        table.commit_select(1, re_sel & SEQ_MASK).unwrap();
        table.on_g2m1_passthrough();
        assert_eq!(table.active_slot(), None);
        assert_eq!(table.installed_mask(), 0x000F);

        let all_cmd = table.prepare_evict_all().unwrap();
        table.commit_evict_all(all_cmd & SEQ_MASK).unwrap();
        assert_eq!(table.installed_mask(), 0);
        assert_eq!(table.used_runs(), 0);
    }

    #[test]
    fn direct_install_commit_cannot_break_partition_or_summary() {
        let mut table = ProfileTable::new();
        let first = sample_slot(0, 300, 0x0300_0000, 300);
        table.commit_install(0, first, 1).unwrap();
        let saved = table.clone();
        for bad in [
            sample_slot(299, 1, 0x0400_0000, 1),
            sample_slot(0, 256, 0x0400_0000, 256),
            sample_slot(300, 212, 0x0400_0000, 211),
        ] {
            assert_eq!(table.commit_install(1, bad, 2), Err(FAULT_TABLE_OOB));
            assert_eq!(table, saved);
        }
        table
            .commit_install(1, sample_slot(300, 212, 0x0400_0000, 212), 2)
            .unwrap();
        assert_eq!(
            StateInfo::decode(table.state_info_word()),
            Ok(table.state_info())
        );
        for (installed_mask, used_runs) in [(0, 1), (1, 0), (3, 1), (u16::MAX, 15)] {
            let state = StateInfo {
                installed_mask,
                used_runs,
                active_slot: None,
            };
            assert!(state.encode().is_err());
            assert!(
                StateInfo::decode(
                    u32::from(installed_mask) | (u32::from(used_runs) << ST_RUNS_SHIFT)
                )
                .is_err()
            );
        }
    }
}
