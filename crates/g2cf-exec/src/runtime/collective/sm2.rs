// SPDX-License-Identifier: MIT OR Apache-2.0
//! Audited private Sync Manager 2 (DCORE2 `SYNC_MNGR_OBJS`) SOB and monitor gateway.
//!
//! Safety invariants enforced unconditionally:
//! 1. **Single `MON_ARM` gateway:** [`Sm2Bank::arm_monitor`] is the ONLY code in
//!    `runtime/collective/` that can access `sm2_objs` or write `MON_ARM` (`+0xe000`).
//!    Nothing else in `nic_card.rs`, `nic_wtd.rs`, or `uverbs.rs` can reach `MON_ARM`.
//! 2. **Strict destination allowlist:** [`Sm2Bank::arm_monitor`] refuses `0x0`, HBM,
//!    protected registers, misaligned addresses, self-looping SOBs, and any address
//!    outside this card's live local LBW targets (`compute_edma` `CP_FENCE3_RDATA_4`,
//!    owned internal scale-up NIC QMAN `CP_FENCE3_RDATA_4`, or private SM2 SOBs)
//!    BEFORE writing any register.
//! 3. **Readback-before-arm ordering:** `MON_CONFIG`, `MON_PAY_ADDRL`, `MON_PAY_ADDRH`,
//!    and `MON_PAY_DATA` are written and read back with exact match + nonzero check,
//!    followed by `fence(Ordering::SeqCst)`, before writing `MON_ARM`.
//! 4. **Zero `MON_ARM` writes at teardown:** `disarm_monitor` is eliminated. When no
//!    monitors were armed (e.g. `audit`, `ping`, `sweep`, `sram`, `reduce`,
//!    `bench-raw-db`, `error-recovery`), teardown performs ZERO monitor register
//!    writes. Any still-armed monitor is made harmless via `MON_STATUS = 0x200`
//!    (`PROT=1, VALID=0`) + `MON_CONFIG = 0` (Tier B `gaudi2.c:11530-11550`) or by
//!    firing its watched private SOB while its allowlisted live local LBW target is
//!    still valid (which also drains parked QMAN `CP_FENCE3` consumers cleanly).
//!
//! Provenance (Tier B, Habana Labs 1.24.2-481):
//! - `specs/gaudi2/asic_reg_structs/sob_objs_regs.h:88-140, 206-212`
//! - `drivers/accel/habanalabs/include/gaudi2/asic_reg/dcore0_sync_mngr_objs_masks.h:23-85`
//! - `drivers/accel/habanalabs/gaudi2/gaudi2.c:11530-11550, 11896-11928`
//! - `drivers/accel/habanalabs/gaudi2/gaudi2_security.c:2712-2774`
//! - `drivers/accel/habanalabs/common/device.c:629-646`

use crate::scal::Api;
use g2cf_proto::network::{
    MAX_PORTS,
    sm2::{
        self as net_sm2, NET_MON_BASE, NET_MON_COUNT, NET_SOB_BASE, NET_SOB_COUNT, SOB_INC_BIT,
        SOB_MAX_VAL, expected_armed_mon_status_host, is_mon_status_armed_for_id,
    },
    topology::{HLS2_EXTERNAL_MASK, nic_qman_fence3_addr},
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub const SM2_INDEX: u32 = net_sm2::SM2_INDEX;
pub const SM2_BASE: u64 = net_sm2::SM2_BASE_64;
pub const SM2_BASE_LBW: u32 = net_sm2::SM2_BASE_LBW;
pub const G2CF_SOB_BASE: u32 = net_sm2::LEGACY_WTD_SOB_BASE;
pub const G2CF_SOB_COUNT: u32 = net_sm2::LEGACY_WTD_SOB_COUNT;
pub const G2CF_MON_BASE: u32 = net_sm2::LEGACY_WTD_MON_BASE;
pub const G2CF_MON_COUNT: u32 = net_sm2::LEGACY_WTD_MON_COUNT;
pub const G2CF_NET_SOB_BASE: u32 = NET_SOB_BASE;
pub const G2CF_NET_SOB_COUNT: u32 = NET_SOB_COUNT;
pub const G2CF_NET_MON_BASE: u32 = NET_MON_BASE;
pub const G2CF_NET_MON_COUNT: u32 = NET_MON_COUNT;

/// SM2 private pool geometry owned by one [`Sm2Bank`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Sm2PoolLayout {
    /// Legacy standalone `nic-wtd.json` pools (`g2cf_sos` `512..=527`, `g2cf_monitors` `640..=663`).
    LegacyWtd,
    /// Frozen unified multi-card network pools (`g2cf_net_sos` `768..=831`,
    /// `g2cf_net_monitors` `768..=815`), strictly disjoint from compute `g2cf_sos`/`g2cf_monitors`.
    UnifiedNet,
}

impl Sm2PoolLayout {
    pub const fn sob_base(self) -> u32 {
        match self {
            Self::LegacyWtd => G2CF_SOB_BASE,
            Self::UnifiedNet => G2CF_NET_SOB_BASE,
        }
    }

    pub const fn sob_count(self) -> u32 {
        match self {
            Self::LegacyWtd => G2CF_SOB_COUNT,
            Self::UnifiedNet => G2CF_NET_SOB_COUNT,
        }
    }

    pub const fn mon_base(self) -> u32 {
        match self {
            Self::LegacyWtd => G2CF_MON_BASE,
            Self::UnifiedNet => G2CF_NET_MON_BASE,
        }
    }

    pub const fn mon_count(self) -> u32 {
        match self {
            Self::LegacyWtd => G2CF_MON_COUNT,
            Self::UnifiedNet => G2CF_NET_MON_COUNT,
        }
    }
}

// Word offsets from `DCORE2_SYNC_MNGR_OBJS` base (`block_sob_objs`, Tier B `sob_objs_regs.h`).
const MON_PAY_ADDRL_WORD_BASE: usize = 0x8000 / 4;
const MON_PAY_ADDRH_WORD_BASE: usize = 0xa000 / 4;
const MON_PAY_DATA_WORD_BASE: usize = 0xc000 / 4;
const MON_ARM_WORD_BASE: usize = 0xe000 / 4;
const MON_CONFIG_WORD_BASE: usize = 0x10000 / 4;
const MON_STATUS_WORD_BASE: usize = 0x12000 / 4;

/// Value written to `MON_STATUS` to disarm without firing (Tier B `gaudi2_restore_user_sm_registers`,
/// `gaudi2.c:11532, 11546`, `sob_objs_regs.h:209`: `valid=0, pending=0, prot=1, priv=0`).
/// On live HL-225 silicon (`net-step2`), writing `0x200` disarms the monitor without firing and
/// reads back `0x0` when the monitor was armed by the host. A monitor armed by a NIC QMAN keeps
/// `PROT` (bit 9): it reads `0x3fd` armed and `0x200` after it fired, whatever the host writes.
pub const MON_STATUS_PROT: u32 = net_sm2::MON_STATUS_PROT;
pub const MON_STATUS_DISARMED_WRITE: u32 = net_sm2::MON_STATUS_PROT;
/// Expected readback of an idle/disarmed host-armed `MON_STATUS` register on HL-225 (Tier A confirmed
/// across hardware reset, post-fire, and post-`MON_STATUS=0x200` disarm write).
pub const MON_STATUS_IDLE: u32 = net_sm2::MON_STATUS_IDLE_HOST;
/// `VALID` (bit 0) + `PENDING` (bits 8:1) mask in `MON_STATUS`.
pub const MON_STATUS_ACTIVE_MASK: u32 = net_sm2::MON_STATUS_ACTIVE_MASK;

/// Compute the exact expected host-armed `MON_STATUS` value for a single-SOB monitor watching
/// private `SOB (G2CF_SOB_BASE + sob_idx)` while that SOB has not yet reached `target`.
///
/// Hardware (`SOB_OBJS`, Tier B `sob_objs_regs.h:126-140`, `gaudi.c:9558-9590`; Tier A HL-225
/// `0x1fd` host-armed / `0x3fd` NIC-QMAN-armed for `SOB 512`): bit 0 is `VALID = 1`, bits `8:1`
/// (`PENDING`) hold `MON_ARM.MASK` (`0xff ^ (1 << (id & 7))`), and bit 9 (`PROT`) is set when
/// armed by an on-card queue.
pub const fn expected_armed_mon_status(sob_idx: u32) -> u32 {
    expected_armed_mon_status_host(G2CF_SOB_BASE + sob_idx)
}

/// Strict idle `MON_STATUS` predicate. Accepts exactly two values, both with `VALID = 0` and
/// `PENDING = 0`: `0x0` (host-armed monitors after firing or disarm, Tier A HL-225) and `0x200`
/// (`PROT` only). `0x200` is the documented reset value (Tier B `sob_objs_regs.h`) and what a
/// monitor armed by an on-card QMAN reads after it fired; a host write does not clear it
/// (Tier A HL-225). Refuses every other bit (`VALID`, `PENDING`, `PRIV`, reserved `31:11`).
pub const fn is_mon_status_idle(st: u32) -> bool {
    net_sm2::is_mon_status_idle(st)
}

/// Strict armed `MON_STATUS` predicate for a single-SOB monitor watching `G2CF_SOB_BASE + sob_idx`
/// while its watched SOB is below `target`: accepts **both** the host-armed form (`0x1fd` for
/// `sob_idx=0`, `0x1fb` for `sob_idx=1`) and the on-card queue-armed form with `PROT` bit 9 set
/// (`0x3fd` / `0x3fb`, Tier A HL-225), and refuses every other value.
pub const fn is_mon_status_armed_for_sob(st: u32, sob_idx: u32) -> bool {
    is_mon_status_armed_for_id(st, G2CF_SOB_BASE + sob_idx)
}

/// Diagnostic trace of one monitor retired by [`Sm2Bank::retire_armed_monitors_detailed`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RetiredMonitorReport {
    pub mon_idx: u32,
    pub before: u32,
    pub after_status_write: Option<u32>,
    pub fired_fallback: bool,
    pub final_status: u32,
}

/// 64-bit LBW addresses of `CP_FENCE3_RDATA_4` for all 5 stock `compute_edma` engines
/// (D0.0, D0.1, D1.0, D1.1, D2.0; Tier B `dcore{0,1,2}_edma{0,1}_qm_regs.h`).
pub const fn compute_edma_fence3_addrs() -> [u64; 5] {
    [
        0x1000_007f_fc1c_a2dc,
        0x1000_007f_fc1d_a2dc,
        0x1000_007f_fc3c_a2dc,
        0x1000_007f_fc3d_a2dc,
        0x1000_007f_fc5c_a2dc,
    ]
}

/// Complete, validated configuration required to arm ONE private SM2 monitor row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MonitorArmConfig {
    /// Relative monitor index in `0..G2CF_MON_COUNT` (maps to SM2 rows `640..664`).
    pub mon_idx: u32,
    /// Relative watched SOB index in `0..G2CF_SOB_COUNT` (maps to SM2 SOBs `512..528`).
    pub sob_idx: u32,
    /// Trigger threshold (`1..=0x7fff`, comparison `>=`). Zero is always refused.
    pub target: u32,
    /// Full 64-bit LBW destination address (must be in this card's allowlist).
    pub dst_lbw64: u64,
    /// 32-bit payload written to `dst_lbw64` when the monitor triggers.
    pub payload_data: u32,
    /// If `true`, teardown retires a still-armed monitor by firing `sob_idx` so any
    /// QMAN `PACKET_FENCE(CP_FENCE3)` consumer drains cleanly without TDR.
    /// If `false`, teardown first clears `MON_STATUS = 0x200` + `MON_CONFIG = 0`
    /// without firing, falling back to firing `sob_idx` only if `valid` stays 1.
    pub retire_by_firing: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ArmedMonitor {
    pub mon_idx: u32,
    pub sob_idx: u32,
    pub target: u32,
    pub dst_lbw64: u64,
    pub payload_data: u32,
    pub retire_by_firing: bool,
}

/// Low-level register I/O for one Sync Manager 2 (`DCORE2_SYNC_MNGR_OBJS`) block.
/// Private to `sm2.rs` so external code cannot touch raw SM2 register offsets.
pub trait Sm2Backend {
    fn read_word(&self, word_off: usize) -> u32;
    fn write_word(&mut self, word_off: usize, val: u32);
}

/// Live hardware SM2 mapping backed by SCAL `sm2_objs` (`scal_get_sm_info(SM=2)`).
pub struct LiveSm2 {
    api: Arc<Api>,
    objs: *mut u32,
}

impl LiveSm2 {
    /// Construct from a verified `scal_get_sm_info(SM=2)` pointer (`objs != null`, aligned).
    ///
    /// # Safety
    /// Caller must ensure `objs` points to the live SCAL SM2 `SYNC_MNGR_OBJS` mapping
    /// and that `LiveSm2` is dropped BEFORE `scal_destroy` / `hlthunk_close`.
    pub unsafe fn new(api: Arc<Api>, objs: *mut u32) -> Result<Self> {
        if objs.is_null() || !objs.is_aligned() {
            return Err("null or misaligned SM2 objects pointer".into());
        }
        Ok(Self { api, objs })
    }
}

impl Sm2Backend for LiveSm2 {
    fn read_word(&self, word_off: usize) -> u32 {
        // SAFETY: `Sm2Bank` strictly restricts `word_off` to verified private SOB/monitor rows.
        unsafe { (self.api.scal_read_mapped_reg)(self.objs.add(word_off)) }
    }

    fn write_word(&mut self, word_off: usize, val: u32) {
        // SAFETY: `Sm2Bank` strictly restricts `word_off` to verified private SOB/monitor rows.
        unsafe {
            (self.api.scal_write_mapped_reg)(self.objs.add(word_off), val);
        }
    }
}

/// Audited owner of one card's private SM2 SOBs (`512..528`) and monitors (`640..664`).
///
/// Dropping `Sm2Bank` automatically invokes [`Self::retire_armed_monitors`] so even
/// early `?` returns or SIGTERM unwinds leave zero armed monitors before `scal_destroy`.
pub struct Sm2Bank<B: Sm2Backend> {
    backend: B,
    module_id: u8,
    layout: Sm2PoolLayout,
    allowed_targets: BTreeSet<u64>,
    /// Subset of `allowed_targets` that target NIC QMAN `CP_FENCE3` registers.
    /// Monitors targeting a NIC fence MUST use `retire_by_firing: false` so an
    /// error teardown NEVER fires a parked wire packet!
    nic_fence_targets: BTreeSet<u64>,
    armed: BTreeMap<u32, ArmedMonitor>,
}

impl<B: Sm2Backend> Sm2Bank<B> {
    pub fn new(backend: B, module_id: u8, owned_hw_ports_mask: u32) -> Result<Self> {
        Self::new_with_layout(backend, module_id, owned_hw_ports_mask, Sm2PoolLayout::LegacyWtd)
    }

    pub fn new_with_layout(
        backend: B,
        module_id: u8,
        owned_hw_ports_mask: u32,
        layout: Sm2PoolLayout,
    ) -> Result<Self> {
        if owned_hw_ports_mask >> MAX_PORTS != 0
            || (owned_hw_ports_mask & HLS2_EXTERNAL_MASK) != 0
        {
            return Err(format!(
                "module {module_id}: invalid owned_hw_ports_mask {owned_hw_ports_mask:#x} for SM2 allowlist"
            )
            .into());
        }
        let mut allowed_targets = BTreeSet::new();
        let mut nic_fence_targets = BTreeSet::new();
        for addr in compute_edma_fence3_addrs() {
            allowed_targets.insert(addr);
        }
        for hw_port in 0..MAX_PORTS as u8 {
            if owned_hw_ports_mask & (1u32 << hw_port) != 0 {
                let addr = nic_qman_fence3_addr(hw_port)
                    .map_err(|e| format!("nic_qman_fence3_addr({hw_port}): {e:?}"))?;
                allowed_targets.insert(addr);
                nic_fence_targets.insert(addr);
            }
        }
        for idx in 0..layout.sob_count() {
            allowed_targets.insert(SM2_BASE + 4 * u64::from(layout.sob_base() + idx));
        }
        Ok(Self {
            backend,
            module_id,
            layout,
            allowed_targets,
            nic_fence_targets,
            armed: BTreeMap::new(),
        })
    }

    pub fn layout(&self) -> Sm2PoolLayout {
        self.layout
    }

    pub fn allowed_targets(&self) -> &BTreeSet<u64> {
        &self.allowed_targets
    }

    pub fn armed_count(&self) -> usize {
        self.armed.len()
    }

    #[cfg(test)]
    pub(crate) fn backend(&self) -> &B {
        &self.backend
    }

    pub fn sob_lbw(&self, idx: u32) -> Result<u32> {
        if idx >= self.layout.sob_count() {
            return Err(format!("module {} SOB index {idx} out of range", self.module_id).into());
        }
        Ok(SM2_BASE_LBW + 4 * (self.layout.sob_base() + idx))
    }

    pub fn sob_lbw64(&self, idx: u32) -> Result<u64> {
        Ok(0x1000_007f_0000_0000 | u64::from(self.sob_lbw(idx)?))
    }

    pub fn read_sob(&self, idx: u32) -> Result<u32> {
        if idx >= self.layout.sob_count() {
            return Err(format!("module {} SOB index {idx} out of range", self.module_id).into());
        }
        Ok(self.backend.read_word((self.layout.sob_base() + idx) as usize))
    }

    pub fn read_all_sobs(&self) -> [u32; G2CF_SOB_COUNT as usize] {
        debug_assert!(self.layout.sob_count() >= G2CF_SOB_COUNT);
        core::array::from_fn(|i| self.backend.read_word(self.layout.sob_base() as usize + i))
    }

    pub fn write_sob(&mut self, idx: u32, raw_val: u32) -> Result<()> {
        if idx >= self.layout.sob_count() {
            return Err(format!("module {} SOB index {idx} out of range", self.module_id).into());
        }
        // Fail closed on malformed short-SOB writes before touching hardware BAR0.
        if (raw_val & SOB_INC_BIT) == 0 {
            if raw_val > SOB_MAX_VAL {
                return Err(format!(
                    "module {} SOB {idx}: invalid set value {raw_val:#x} (> {SOB_MAX_VAL:#x})",
                    self.module_id
                )
                .into());
            }
        } else {
            let low16 = (raw_val & 0xffff) as u16;
            if (raw_val & 0x7fff_0000) != 0 || low16 == 0 || low16 == 0x8000 {
                return Err(format!(
                    "module {} SOB {idx}: invalid signed-add word {raw_val:#x}",
                    self.module_id
                )
                .into());
            }
        }
        self.backend
            .write_word((self.layout.sob_base() + idx) as usize, raw_val);
        fence(Ordering::SeqCst);
        Ok(())
    }

    pub fn clear_sob(&mut self, idx: u32) -> Result<()> {
        self.write_sob(idx, 0)?;
        let got = self.read_sob(idx)?;
        if got != 0 {
            return Err(format!(
                "module {} SOB {idx} failed to clear (got {got:#x})",
                self.module_id
            )
            .into());
        }
        Ok(())
    }

    pub fn clear_all_sobs(&mut self) -> Result<()> {
        for i in 0..self.layout.sob_count() {
            self.clear_sob(i)?;
        }
        Ok(())
    }

    /// Read `MON_STATUS` for one private monitor row inside this bank's pool. Read-only, safe anytime.
    pub fn read_mon_status(&self, mon_idx: u32) -> Result<u32> {
        if mon_idx >= self.layout.mon_count() {
            return Err(
                format!("module {} monitor index {mon_idx} out of range", self.module_id).into(),
            );
        }
        let row = (self.layout.mon_base() + mon_idx) as usize;
        Ok(self.backend.read_word(MON_STATUS_WORD_BASE + row))
    }

    /// Read-only audit proving every monitor in this bank's pool is strictly idle (`0x0` or `0x200`).
    pub fn audit_pool_monitors_idle(&self) -> Result<Vec<u32>> {
        let count = self.layout.mon_count() as usize;
        let mut statuses = vec![0u32; count];
        let mut bad = Vec::new();
        for (i, slot) in statuses.iter_mut().enumerate() {
            let st = self.read_mon_status(i as u32)?;
            *slot = st;
            if !is_mon_status_idle(st) {
                bad.push(format!(
                    "mon[{i}](row={})={st:#x}(valid={} pending={:#x} prot={} priv={} rsvd={:#x})",
                    self.layout.mon_base() + i as u32,
                    st & 1,
                    (st >> 1) & 0xff,
                    (st >> 9) & 1,
                    (st >> 10) & 1,
                    st >> 11
                ));
            }
        }
        if !bad.is_empty() {
            return Err(format!(
                "module {} SM2 private monitors not in strict idle (expected 0x0 or 0x200): {}",
                self.module_id,
                bad.join(", ")
            )
            .into());
        }
        Ok(statuses)
    }

    /// Read-only audit proving ALL 24 legacy private monitors (`640..663`) are strictly idle
    /// (`0x0` or `0x200`).
    pub fn audit_monitors_idle(&self) -> Result<[u32; G2CF_MON_COUNT as usize]> {
        let v = self.audit_pool_monitors_idle()?;
        let mut out = [0u32; G2CF_MON_COUNT as usize];
        out.copy_from_slice(&v[..G2CF_MON_COUNT as usize]);
        Ok(out)
    }

    /// Validate a [`MonitorArmConfig`] before touching ANY hardware register.
    pub fn validate_arm_config(&self, cfg: &MonitorArmConfig) -> Result<()> {
        if cfg.mon_idx >= self.layout.mon_count() {
            return Err(format!(
                "module {}: monitor index {} >= {}",
                self.module_id,
                cfg.mon_idx,
                self.layout.mon_count()
            )
            .into());
        }
        if cfg.sob_idx >= self.layout.sob_count() {
            return Err(format!(
                "module {}: SOB index {} >= {}",
                self.module_id,
                cfg.sob_idx,
                self.layout.sob_count()
            )
            .into());
        }
        if cfg.target == 0 || cfg.target > 0x7fff {
            return Err(format!(
                "module {}: invalid monitor target {} (must be 1..=0x7fff)",
                self.module_id, cfg.target
            )
            .into());
        }
        if cfg.dst_lbw64 == 0
            || !cfg.dst_lbw64.is_multiple_of(4)
            || (cfg.dst_lbw64 >> 32) != 0x1000_007f
            || !self.allowed_targets.contains(&cfg.dst_lbw64)
        {
            return Err(format!(
                "module {}: refusing to arm monitor {} with disallowed payload address {:#018x}",
                self.module_id, cfg.mon_idx, cfg.dst_lbw64
            )
            .into());
        }
        if cfg.retire_by_firing && self.nic_fence_targets.contains(&cfg.dst_lbw64) {
            return Err(format!(
                "module {}: refusing to arm NIC QMAN CP_FENCE3 monitor {} ({:#018x}) with retire_by_firing=true (error teardown must never release a parked wire packet)",
                self.module_id, cfg.mon_idx, cfg.dst_lbw64
            )
            .into());
        }
        let watched_sob_addr = self.sob_lbw64(cfg.sob_idx)?;
        if cfg.dst_lbw64 == watched_sob_addr {
            return Err(format!(
                "module {}: refusing self-looping monitor {} targeting its own watched SOB {}",
                self.module_id, cfg.mon_idx, cfg.sob_idx
            )
            .into());
        }
        let st = self.read_mon_status(cfg.mon_idx)?;
        if !is_mon_status_idle(st) {
            return Err(format!(
                "module {}: refusing to arm monitor {} with unexpected MON_STATUS={st:#x} (expected 0x0)",
                self.module_id, cfg.mon_idx
            )
            .into());
        }
        Ok(())
    }

    /// **SOLE function allowed to write SM2 `MON_ARM`.**
    ///
    /// Takes the complete [`MonitorArmConfig`], refuses `0` or any address outside this
    /// card's allowlisted local LBW targets BEFORE writing any register, writes and reads
    /// back `MON_CONFIG`, `MON_PAY_ADDRL`, `MON_PAY_ADDRH`, `MON_PAY_DATA`, enforces a
    /// full memory fence, records the active monitor for teardown, and ONLY THEN writes
    /// `MON_ARM`.
    pub fn arm_monitor(&mut self, cfg: MonitorArmConfig) -> Result<()> {
        self.validate_arm_config(&cfg)?;

        let row = (self.layout.mon_base() + cfg.mon_idx) as usize;
        let id = self.layout.sob_base() + cfg.sob_idx;
        let mask = 0xff ^ (1u32 << (id & 7));
        debug_assert_ne!(mask, 0xff);
        let arm = ((id >> 3) & 0xff) | (mask << 8) | (cfg.target << 17);
        let mon_cfg = (id >> 11) << 16;
        let addr_lo = cfg.dst_lbw64 as u32;
        let addr_hi = (cfg.dst_lbw64 >> 32) as u32;

        let cfg_writes = [
            ("MON_CONFIG", MON_CONFIG_WORD_BASE + row, mon_cfg),
            ("MON_PAY_ADDRL", MON_PAY_ADDRL_WORD_BASE + row, addr_lo),
            ("MON_PAY_ADDRH", MON_PAY_ADDRH_WORD_BASE + row, addr_hi),
            ("MON_PAY_DATA", MON_PAY_DATA_WORD_BASE + row, cfg.payload_data),
        ];
        for (name, word_off, expected) in cfg_writes {
            self.backend.write_word(word_off, expected);
            let got = self.backend.read_word(word_off);
            if got != expected {
                return Err(format!(
                    "module {} SM2 monitor {} {name} readback mismatch: wrote {expected:#x}, read {got:#x} (aborted before MON_ARM)",
                    self.module_id, cfg.mon_idx
                )
                .into());
            }
        }
        // Final combined address readback guard right before MON_ARM.
        let rb_lo = self.backend.read_word(MON_PAY_ADDRL_WORD_BASE + row);
        let rb_hi = self.backend.read_word(MON_PAY_ADDRH_WORD_BASE + row);
        let rb_addr = (u64::from(rb_hi) << 32) | u64::from(rb_lo);
        if rb_addr == 0 || rb_addr != cfg.dst_lbw64 {
            return Err(format!(
                "module {} SM2 monitor {} payload address readback {rb_addr:#018x} != expected {:#018x} (aborted before MON_ARM)",
                self.module_id, cfg.mon_idx, cfg.dst_lbw64
            )
            .into());
        }

        fence(Ordering::SeqCst);
        self.armed.insert(
            cfg.mon_idx,
            ArmedMonitor {
                mon_idx: cfg.mon_idx,
                sob_idx: cfg.sob_idx,
                target: cfg.target,
                dst_lbw64: cfg.dst_lbw64,
                payload_data: cfg.payload_data,
                retire_by_firing: cfg.retire_by_firing,
            },
        );
        // SOLE `MON_ARM` write in the entire collective runtime.
        self.backend.write_word(MON_ARM_WORD_BASE + row, arm);
        fence(Ordering::SeqCst);
        Ok(())
    }

    /// Configure and read back `MON_CONFIG`, `MON_PAY_ADDRL`, `MON_PAY_ADDRH`, and
    /// `MON_PAY_DATA` for a private SM2 monitor row **without writing `MON_ARM`**, so
    /// an on-card QMAN (e.g. NIC QMAN CP4 in the `Q1` experiment) can issue `MON_ARM`
    /// itself. Enforces the exact same destination allowlist and readback guards as
    /// [`Self::arm_monitor`], verifies `MON_STATUS` remains `0x0`, registers the row
    /// for silent teardown (`retire_by_firing: false`), and returns the exact `MON_ARM`
    /// register value for the watched `(sob_idx, target)`.
    pub fn configure_monitor_unarmed(&mut self, cfg: MonitorArmConfig) -> Result<u32> {
        self.validate_arm_config(&cfg)?;

        let row = (self.layout.mon_base() + cfg.mon_idx) as usize;
        let id = self.layout.sob_base() + cfg.sob_idx;
        let mask = 0xff ^ (1u32 << (id & 7));
        debug_assert_ne!(mask, 0xff);
        let arm = ((id >> 3) & 0xff) | (mask << 8) | (cfg.target << 17);
        let mon_cfg = (id >> 11) << 16;
        let addr_lo = cfg.dst_lbw64 as u32;
        let addr_hi = (cfg.dst_lbw64 >> 32) as u32;

        let cfg_writes = [
            ("MON_CONFIG", MON_CONFIG_WORD_BASE + row, mon_cfg),
            ("MON_PAY_ADDRL", MON_PAY_ADDRL_WORD_BASE + row, addr_lo),
            ("MON_PAY_ADDRH", MON_PAY_ADDRH_WORD_BASE + row, addr_hi),
            ("MON_PAY_DATA", MON_PAY_DATA_WORD_BASE + row, cfg.payload_data),
        ];
        for (name, word_off, expected) in cfg_writes {
            self.backend.write_word(word_off, expected);
            let got = self.backend.read_word(word_off);
            if got != expected {
                return Err(format!(
                    "module {} SM2 monitor {} {name} readback mismatch: wrote {expected:#x}, read {got:#x}",
                    self.module_id, cfg.mon_idx
                )
                .into());
            }
        }
        let rb_lo = self.backend.read_word(MON_PAY_ADDRL_WORD_BASE + row);
        let rb_hi = self.backend.read_word(MON_PAY_ADDRH_WORD_BASE + row);
        let rb_addr = (u64::from(rb_hi) << 32) | u64::from(rb_lo);
        if rb_addr == 0 || rb_addr != cfg.dst_lbw64 {
            return Err(format!(
                "module {} SM2 monitor {} payload address readback {rb_addr:#018x} != expected {:#018x}",
                self.module_id, cfg.mon_idx, cfg.dst_lbw64
            )
            .into());
        }
        fence(Ordering::SeqCst);
        let st = self.read_mon_status(cfg.mon_idx)?;
        if !is_mon_status_idle(st) {
            return Err(format!(
                "module {} SM2 monitor {} unexpectedly active after unarmed config: MON_STATUS={st:#x}",
                self.module_id, cfg.mon_idx
            )
            .into());
        }
        // Track for teardown so any QMAN-armed monitor left active on abort is retired safely
        // (`validate_arm_config` already forbids `retire_by_firing=true` on any NIC fence target).
        self.armed.insert(
            cfg.mon_idx,
            ArmedMonitor {
                mon_idx: cfg.mon_idx,
                sob_idx: cfg.sob_idx,
                target: cfg.target,
                dst_lbw64: cfg.dst_lbw64,
                payload_data: cfg.payload_data,
                retire_by_firing: cfg.retire_by_firing,
            },
        );
        Ok(arm)
    }

    /// Silently disarm ONLY tracked monitors targeting NIC QMAN `CP_FENCE3` registers
    /// (`retire_by_firing == false`), leaving compute-engine waiter monitors (such as
    /// `DCORE0_EDMA_0`) armed so parked compute queues can be drained cleanly via `arr`
    /// writes without firing any parked NIC slots against destroyed QPs.
    pub fn retire_nic_monitors_only(&mut self) -> Result<usize> {
        let nic_keys: Vec<u32> = self
            .armed
            .iter()
            .filter(|(_, info)| self.nic_fence_targets.contains(&info.dst_lbw64))
            .map(|(&k, _)| k)
            .collect();
        if nic_keys.is_empty() {
            return Ok(0);
        }
        let mut retired = 0usize;
        let mut errors = Vec::new();
        for mon_idx in nic_keys {
            let Some(_info) = self.armed.remove(&mon_idx) else {
                continue;
            };
            let row = (self.layout.mon_base() + mon_idx) as usize;
            let st = self.backend.read_word(MON_STATUS_WORD_BASE + row);
            if st & 1 == 0 {
                continue;
            }
            self.backend
                .write_word(MON_STATUS_WORD_BASE + row, MON_STATUS_DISARMED_WRITE);
            self.backend.write_word(MON_CONFIG_WORD_BASE + row, 0);
            fence(Ordering::SeqCst);
            let final_status = self.backend.read_word(MON_STATUS_WORD_BASE + row);
            if !is_mon_status_idle(final_status) {
                errors.push(format!(
                    "module {} NIC monitor {mon_idx} (row={row}) remained active ({final_status:#x}) after silent disarm",
                    self.module_id
                ));
            }
            retired += 1;
        }
        if !errors.is_empty() {
            return Err(errors.join("; ").into());
        }
        Ok(retired)
    }

    /// Make every armed monitor tracked by this card harmless before closing SCAL/fd.
    ///
    /// - If zero monitors were armed (`audit`, `ping`, `sweep`, `sram`, `reduce`,
    ///   `bench-raw-db`, `error-recovery`), performs **ZERO** register writes and
    ///   returns `Ok(0)`.
    /// - NEVER writes `MON_ARM`.
    /// - For each tracked monitor whose `MON_STATUS.valid` is still `1`:
    ///   1. If `!retire_by_firing`, clears `MON_STATUS = 0x200` (`PROT=1, VALID=0`)
    ///      and `MON_CONFIG = 0` (exact Tier B `gaudi2_restore_user_sm_registers`,
    ///      `gaudi2.c:11532-11547`) and reads back `MON_STATUS`.
    ///   2. If `retire_by_firing` (parked QMAN `CP_FENCE3` consumer) OR if `MON_STATUS.valid`
    ///      is still `1` after step 1, writes `target` to its watched private SOB while
    ///      its allowlisted live local LBW target is still valid so hardware fires and
    ///      auto-disarms the monitor (`valid -> 0`).
    /// - Returns the number of monitors that were still armed and had to be retired.
    pub fn retire_armed_monitors(&mut self) -> Result<usize> {
        Ok(self.retire_armed_monitors_detailed()?.len())
    }

    /// Detailed variant of [`Self::retire_armed_monitors`] returning the exact `MON_STATUS`
    /// transitions observed for every monitor that was still armed at retirement time.
    pub fn retire_armed_monitors_detailed(&mut self) -> Result<Vec<RetiredMonitorReport>> {
        if self.armed.is_empty() {
            return Ok(Vec::new());
        }
        let tracked = std::mem::take(&mut self.armed);
        let mut reports = Vec::new();
        let mut errors = Vec::new();
        for (mon_idx, info) in tracked {
            let row = (self.layout.mon_base() + mon_idx) as usize;
            let mut st = self.backend.read_word(MON_STATUS_WORD_BASE + row);
            if st & 1 == 0 {
                // Already fired and auto-disarmed by hardware; wait briefly for `PENDING[8:1]`
                // (8-bit per-SOB satisfaction mask) to clear to `0x0` alongside `VALID`.
                let deadline = std::time::Instant::now() + std::time::Duration::from_millis(10);
                while (st & MON_STATUS_ACTIVE_MASK) != 0 && std::time::Instant::now() < deadline {
                    std::thread::sleep(std::time::Duration::from_micros(50));
                    st = self.backend.read_word(MON_STATUS_WORD_BASE + row);
                }
                if !is_mon_status_idle(st) {
                    errors.push(format!(
                        "module {} monitor {mon_idx} (row={row}) unexpected post-fire MON_STATUS={st:#x} (expected 0x0)",
                        self.module_id
                    ));
                }
                continue;
            }
            let before = st;
            let mut after_status_write = None;
            if !info.retire_by_firing {
                // Tier B `gaudi2_restore_user_sm_registers` (`gaudi2.c:11532-11547`) & Tier A
                // HL-225 verified: writing `0x200` (`PROT=1, VALID=0, PENDING=0`) to `MON_STATUS`
                // and `0` to `MON_CONFIG` disarms the monitor without firing (`after_wr == 0x0`).
                self.backend
                    .write_word(MON_STATUS_WORD_BASE + row, MON_STATUS_DISARMED_WRITE);
                self.backend.write_word(MON_CONFIG_WORD_BASE + row, 0);
                fence(Ordering::SeqCst);
                after_status_write = Some(self.backend.read_word(MON_STATUS_WORD_BASE + row));
            }
            let after_status = after_status_write
                .unwrap_or_else(|| self.backend.read_word(MON_STATUS_WORD_BASE + row));
            let mut fired_fallback = false;
            if after_status & 1 != 0 {
                // Either `retire_by_firing == true` (to unblock a parked QMAN fence) or
                // `MON_STATUS` write did not clear `valid`; let the monitor fire safely
                // to its verified live local LBW target while the card is still open.
                fired_fallback = true;
                self.backend
                    .write_word((self.layout.sob_base() + info.sob_idx) as usize, info.target);
                fence(Ordering::SeqCst);
            }
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(10);
            let mut final_status = self.backend.read_word(MON_STATUS_WORD_BASE + row);
            while (final_status & MON_STATUS_ACTIVE_MASK) != 0
                && std::time::Instant::now() < deadline
            {
                std::thread::sleep(std::time::Duration::from_micros(50));
                final_status = self.backend.read_word(MON_STATUS_WORD_BASE + row);
            }
            if !is_mon_status_idle(final_status) {
                errors.push(format!(
                    "module {} monitor {mon_idx} (row={row}) unexpected MON_STATUS={final_status:#x} after retirement",
                    self.module_id
                ));
            }
            reports.push(RetiredMonitorReport {
                mon_idx,
                before,
                after_status_write,
                fired_fallback,
                final_status,
            });
        }
        if !errors.is_empty() {
            return Err(errors.join("; ").into());
        }
        Ok(reports)
    }
}

impl<B: Sm2Backend> Drop for Sm2Bank<B> {
    fn drop(&mut self) {
        let _ = self.retire_armed_monitors();
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use g2cf_proto::network::sm2::{SOB_ADD_ONE, SOB_SUB_ONE, SobHwError, sob_apply_write};

    #[derive(Clone, Debug, Eq, PartialEq)]
    enum Sm2Op {
        Read { word_off: usize, val: u32 },
        Write { word_off: usize, val: u32 },
    }

    #[derive(Clone, Debug, Eq, PartialEq)]
    struct AxiWrite {
        row: usize,
        addr: u64,
        data: u32,
    }

    #[derive(Clone, Debug, Eq, PartialEq)]
    enum Sm2AxiFault {
        PageFaultOnZero { row: usize, data: u32 },
        DisallowedTarget { row: usize, addr: u64, data: u32 },
        SobCardReset { sob_id: usize, raw: u32, err: SobHwError },
    }

    /// Faithful offline hardware model of Gaudi 2 `DCORE2_SYNC_MNGR_OBJS` (`block_sob_objs`,
    /// Tier B `sob_objs_regs.h` & `dcore0_sync_mngr_objs_masks.h`).
    struct FakeSm2 {
        sob: Vec<u32>,
        pay_addrl: Vec<u32>,
        pay_addrh: Vec<u32>,
        pay_data: Vec<u32>,
        arm: Vec<u32>,
        config: Vec<u32>,
        status: Vec<u32>,
        allowed_axi_targets: BTreeSet<u64>,
        mon_status_write_ignored: bool,
        corrupt_addrl_readback: Option<u32>,
        ops: std::cell::RefCell<Vec<Sm2Op>>,
        axi_writes: Vec<AxiWrite>,
        faults: Vec<Sm2AxiFault>,
    }

    impl FakeSm2 {
        fn new(owned_hw_ports_mask: u32) -> Self {
            let mut allowed_axi_targets = BTreeSet::new();
            for addr in compute_edma_fence3_addrs() {
                allowed_axi_targets.insert(addr);
            }
            for p in 0..MAX_PORTS as u8 {
                if owned_hw_ports_mask & (1u32 << p) != 0 {
                    allowed_axi_targets.insert(nic_qman_fence3_addr(p).unwrap());
                }
            }
            for idx in 0..G2CF_SOB_COUNT {
                allowed_axi_targets.insert(SM2_BASE + 4 * u64::from(G2CF_SOB_BASE + idx));
            }
            Self {
                sob: vec![0; 8192],
                pay_addrl: vec![0; 2048],
                pay_addrh: vec![0; 2048],
                pay_data: vec![0; 2048],
                arm: vec![0; 2048],
                config: vec![0; 2048],
                // Tier A HL-225 silicon idle readback: `MON_STATUS = 0x0` (`VALID=0, PENDING=0, PROT=0, PRIV=0`).
                status: vec![MON_STATUS_IDLE; 2048],
                allowed_axi_targets,
                mon_status_write_ignored: false,
                corrupt_addrl_readback: None,
                ops: std::cell::RefCell::new(Vec::new()),
                axi_writes: Vec::new(),
                faults: Vec::new(),
            }
        }

        fn evaluate_monitor(&mut self, row: usize) {
            if self.status[row] & 1 == 0 {
                return;
            }
            let arm = self.arm[row];
            let sid = arm & 0xff;
            let mask = (arm >> 8) & 0xff;
            let sop = (arm >> 16) & 1; // 0: >=, 1: ==
            let sod = (arm >> 17) & 0x7fff;
            let msb_sid = (self.config[row] >> 16) & 0xf;
            let group = (msb_sid << 8) | sid;

            // Every bit in `PENDING[8:1]` represents one SOB in the 8-SOB group:
            // bit `b` is `1` when masked/unwatched (`mask & (1 << b) != 0`) OR when its
            // SOB already satisfies `sop`/`sod`. Notably `mask == 0xff` sets all 8 bits to `1`
            // immediately upon arming (a trap if `MON_PAY_ADDR` is still 0).
            let mut pending_bits = mask & 0xff;
            for bit in 0..8u32 {
                if mask & (1 << bit) != 0 {
                    continue;
                }
                let sob_id = (group * 8 + bit) as usize;
                let cur = self.sob.get(sob_id).copied().unwrap_or(0) & 0x7fff;
                let ok = if sop == 0 { cur >= sod } else { cur == sod };
                if ok {
                    pending_bits |= 1 << bit;
                }
            }
            if pending_bits != 0xff {
                // Still armed: VALID=1, PENDING=pending_bits (Tier A HL-225: 0x1fd for 0xfe, 0x1fb for 0xfd).
                self.status[row] = 1u32 | (pending_bits << 1);
                return;
            }

            // Triggered! Clear VALID and PENDING to 0x0 and emit the AXI write to (pay_addrh << 32 | pay_addrl).
            self.status[row] = MON_STATUS_IDLE;
            let addr = (u64::from(self.pay_addrh[row]) << 32) | u64::from(self.pay_addrl[row]);
            let data = self.pay_data[row];
            self.axi_writes.push(AxiWrite { row, addr, data });
            if addr == 0 {
                self.faults.push(Sm2AxiFault::PageFaultOnZero { row, data });
                return;
            }
            if !self.allowed_axi_targets.contains(&addr) {
                self.faults
                    .push(Sm2AxiFault::DisallowedTarget { row, addr, data });
                return;
            }
            // If the target is one of our SM2 SOBs, apply the write into `self.sob` too!
            if (SM2_BASE..SM2_BASE + 8192 * 4).contains(&addr) {
                let sob_id = ((addr - SM2_BASE) / 4) as usize;
                self.apply_sob_write(sob_id, data);
            }
        }

        fn apply_sob_write(&mut self, sob_id: usize, raw: u32) {
            let cur = self.sob[sob_id] as u16;
            match sob_apply_write(cur, raw) {
                Ok(next) => self.sob[sob_id] = u32::from(next),
                Err(err) => {
                    self.faults.push(Sm2AxiFault::SobCardReset { sob_id, raw, err });
                }
            }
        }

        fn mon_arm_write_count(&self) -> usize {
            self.ops
                .borrow()
                .iter()
                .filter(|op| {
                    matches!(
                        op,
                        Sm2Op::Write { word_off, .. }
                            if *word_off >= MON_ARM_WORD_BASE
                                && *word_off < MON_ARM_WORD_BASE + 2048
                    )
                })
                .count()
        }

        fn active_monitor_rows(&self) -> Vec<usize> {
            (G2CF_MON_BASE as usize..(G2CF_MON_BASE + G2CF_MON_COUNT) as usize)
                .filter(|&row| self.status[row] & 1 != 0)
                .collect()
        }
    }

    impl Sm2Backend for FakeSm2 {
        fn read_word(&self, word_off: usize) -> u32 {
            let val = if word_off < 8192 {
                self.sob[word_off]
            } else if word_off < MON_PAY_ADDRH_WORD_BASE {
                let raw = self.pay_addrl[word_off - MON_PAY_ADDRL_WORD_BASE];
                self.corrupt_addrl_readback.unwrap_or(raw)
            } else if word_off < MON_PAY_DATA_WORD_BASE {
                self.pay_addrh[word_off - MON_PAY_ADDRH_WORD_BASE]
            } else if word_off < MON_ARM_WORD_BASE {
                self.pay_data[word_off - MON_PAY_DATA_WORD_BASE]
            } else if word_off < MON_CONFIG_WORD_BASE {
                self.arm[word_off - MON_ARM_WORD_BASE]
            } else if word_off < MON_STATUS_WORD_BASE {
                self.config[word_off - MON_CONFIG_WORD_BASE]
            } else if word_off < MON_STATUS_WORD_BASE + 2048 {
                self.status[word_off - MON_STATUS_WORD_BASE]
            } else {
                panic!("out-of-range SM2 read word_off={word_off:#x}");
            };
            self.ops.borrow_mut().push(Sm2Op::Read { word_off, val });
            val
        }

        fn write_word(&mut self, word_off: usize, val: u32) {
            self.ops.borrow_mut().push(Sm2Op::Write { word_off, val });
            if word_off < 8192 {
                self.apply_sob_write(word_off, val);
                for row in 0..2048 {
                    if self.status[row] & 1 != 0 {
                        self.evaluate_monitor(row);
                    }
                }
            } else if word_off < MON_PAY_ADDRH_WORD_BASE {
                self.pay_addrl[word_off - MON_PAY_ADDRL_WORD_BASE] = val;
            } else if word_off < MON_PAY_DATA_WORD_BASE {
                self.pay_addrh[word_off - MON_PAY_ADDRH_WORD_BASE] = val;
            } else if word_off < MON_ARM_WORD_BASE {
                self.pay_data[word_off - MON_PAY_DATA_WORD_BASE] = val;
            } else if word_off < MON_CONFIG_WORD_BASE {
                let row = word_off - MON_ARM_WORD_BASE;
                self.arm[row] = val;
                self.status[row] |= 1; // Writing MON_ARM ALWAYS arms the monitor!
                self.evaluate_monitor(row);
            } else if word_off < MON_STATUS_WORD_BASE {
                self.config[word_off - MON_CONFIG_WORD_BASE] = val;
            } else if word_off < MON_STATUS_WORD_BASE + 2048 {
                if !self.mon_status_write_ignored {
                    // Tier A HL-225: writing `0x200` clears VALID & PENDING and reads back `0x0`
                    // for a host-armed monitor, the only kind this fake arms.
                    self.status[word_off - MON_STATUS_WORD_BASE] = val & MON_STATUS_ACTIVE_MASK;
                }
            } else {
                panic!("out-of-range SM2 write word_off={word_off:#x}");
            }
        }
    }

    const MUTUAL_HW_MASK: u32 = (1 << 19) | (1 << 20) | (1 << 21);

    /// Reproduces the `MON_ARM = 0x0000_ff00` trap: writing `mask = 0xff`
    /// to `MON_ARM[640..663]` whose `MON_PAY_ADDR` is still 0 immediately fires an AXI
    /// write to `va 0x0` (`PMMU0_PAGE_FAULT_WR_PERM` + `SM2_AXI_ERROR_RESPONSE`).
    #[test]
    fn old_disarm_monitor_faults_on_va_zero_in_sm2_model() {
        let mut fake = FakeSm2::new(MUTUAL_HW_MASK);
        // Simulate old `WtdFabric::teardown_ib` calling `disarm_monitor(0..24)`.
        for m in 0..G2CF_MON_COUNT as usize {
            let row = G2CF_MON_BASE as usize + m;
            fake.write_word(MON_ARM_WORD_BASE + row, 0x0000_ff00);
        }
        assert_eq!(fake.faults.len(), G2CF_MON_COUNT as usize);
        assert_eq!(
            fake.faults[0],
            Sm2AxiFault::PageFaultOnZero { row: 640, data: 0 }
        );
        assert_eq!(fake.axi_writes[0].addr, 0);
    }

    /// Proves the new teardown for zero-monitor paths (`audit`, `ping`, `sweep`, `sram`,
    /// `reduce`, `bench-raw-db`, `error-recovery`) writes ZERO `MON_ARM` registers and
    /// causes ZERO AXI writes or faults.
    #[test]
    fn new_zero_monitor_teardown_writes_zero_mon_arm_and_zero_axi_faults() {
        let mut bank = Sm2Bank::new(FakeSm2::new(MUTUAL_HW_MASK), 5, MUTUAL_HW_MASK).unwrap();
        let statuses = bank.audit_monitors_idle().unwrap();
        assert!(statuses.iter().all(|&s| s == MON_STATUS_IDLE));
        bank.clear_all_sobs().unwrap();
        assert_eq!(bank.retire_armed_monitors().unwrap(), 0);
        bank.clear_all_sobs().unwrap();

        let fake = bank.backend();
        assert_eq!(fake.mon_arm_write_count(), 0);
        assert!(fake.axi_writes.is_empty());
        assert!(fake.faults.is_empty());
        assert!(fake.active_monitor_rows().is_empty());
    }

    /// Proves the single `arm_monitor` gateway refuses `0`, HBM, unowned NIC ports,
    /// external NIC ports, protected registers, self-looping SOBs, bad indices, and
    /// `target == 0` BEFORE touching any hardware register.
    #[test]
    fn arm_monitor_refuses_zero_and_out_of_window_addresses_before_any_write() {
        let mut bank = Sm2Bank::new(FakeSm2::new(MUTUAL_HW_MASK), 5, MUTUAL_HW_MASK).unwrap();
        let valid_edma = compute_edma_fence3_addrs()[0];
        let unowned_nic = nic_qman_fence3_addr(0).unwrap();
        let external_nic = nic_qman_fence3_addr(8).unwrap();
        let self_sob = bank.sob_lbw64(0).unwrap();

        let bad_cases = [
            // va 0x0
            MonitorArmConfig {
                mon_idx: 0,
                sob_idx: 0,
                target: 1,
                dst_lbw64: 0,
                payload_data: 1,
                retire_by_firing: false,
            },
            // Zero low 32 bits inside LBW upper window
            MonitorArmConfig {
                mon_idx: 0,
                sob_idx: 0,
                target: 1,
                dst_lbw64: 0x1000_007f_0000_0000,
                payload_data: 1,
                retire_by_firing: false,
            },
            // HBM address (outside allowed LBW windows)
            MonitorArmConfig {
                mon_idx: 0,
                sob_idx: 0,
                target: 1,
                dst_lbw64: 0x1001_6001_0000_0000,
                payload_data: 1,
                retire_by_firing: false,
            },
            // First 128 MiB HBM
            MonitorArmConfig {
                mon_idx: 0,
                sob_idx: 0,
                target: 1,
                dst_lbw64: 0x1001_6000_0000_1000,
                payload_data: 1,
                retire_by_firing: false,
            },
            // Unowned NIC port QMAN
            MonitorArmConfig {
                mon_idx: 0,
                sob_idx: 0,
                target: 1,
                dst_lbw64: unowned_nic,
                payload_data: 1,
                retire_by_firing: false,
            },
            // External NIC port QMAN
            MonitorArmConfig {
                mon_idx: 0,
                sob_idx: 0,
                target: 1,
                dst_lbw64: external_nic,
                payload_data: 1,
                retire_by_firing: false,
            },
            // Protected SM2 SM_SEC register
            MonitorArmConfig {
                mon_idx: 0,
                sob_idx: 0,
                target: 1,
                dst_lbw64: SM2_BASE + 0x14000,
                payload_data: 1,
                retire_by_firing: false,
            },
            // Unaligned valid base + 2
            MonitorArmConfig {
                mon_idx: 0,
                sob_idx: 0,
                target: 1,
                dst_lbw64: valid_edma + 2,
                payload_data: 1,
                retire_by_firing: false,
            },
            // Self-looping SOB
            MonitorArmConfig {
                mon_idx: 0,
                sob_idx: 0,
                target: 1,
                dst_lbw64: self_sob,
                payload_data: SOB_ADD_ONE,
                retire_by_firing: false,
            },
            // target == 0
            MonitorArmConfig {
                mon_idx: 0,
                sob_idx: 0,
                target: 0,
                dst_lbw64: valid_edma,
                payload_data: 1,
                retire_by_firing: false,
            },
            // target > 0x7fff
            MonitorArmConfig {
                mon_idx: 0,
                sob_idx: 0,
                target: 0x8000,
                dst_lbw64: valid_edma,
                payload_data: 1,
                retire_by_firing: false,
            },
            // mon_idx out of range
            MonitorArmConfig {
                mon_idx: G2CF_MON_COUNT,
                sob_idx: 0,
                target: 1,
                dst_lbw64: valid_edma,
                payload_data: 1,
                retire_by_firing: false,
            },
            // sob_idx out of range
            MonitorArmConfig {
                mon_idx: 0,
                sob_idx: G2CF_SOB_COUNT,
                target: 1,
                dst_lbw64: valid_edma,
                payload_data: 1,
                retire_by_firing: false,
            },
        ];

        for cfg in bad_cases {
            assert!(bank.arm_monitor(cfg).is_err(), "expected refusal for {cfg:?}");
        }
        let writes: Vec<_> = bank
            .backend()
            .ops
            .borrow()
            .iter()
            .filter(|op| matches!(op, Sm2Op::Write { .. }))
            .cloned()
            .collect();
        assert!(writes.is_empty(), "refused arm_monitor wrote regs: {writes:?}");
        assert!(bank.backend().faults.is_empty());
    }

    /// Proves write-then-readback ordering strictly precedes `MON_ARM`, that the monitor
    /// stays armed until `sob >= target`, fires exact `(dst, data)`, and auto-disarms.
    #[test]
    fn arm_monitor_enforces_write_readback_order_and_fires_only_at_target() {
        let mut bank = Sm2Bank::new(FakeSm2::new(MUTUAL_HW_MASK), 5, MUTUAL_HW_MASK).unwrap();
        let dst_sob3 = bank.sob_lbw64(3).unwrap();
        let cfg = MonitorArmConfig {
            mon_idx: 0,
            sob_idx: 0,
            target: 2,
            dst_lbw64: dst_sob3,
            payload_data: SOB_ADD_ONE,
            retire_by_firing: false,
        };
        bank.arm_monitor(cfg).unwrap();
        assert_eq!(bank.read_mon_status(0).unwrap() & 1, 1);
        assert_eq!(bank.read_sob(3).unwrap(), 0);
        assert!(bank.backend().axi_writes.is_empty());

        // Refuses re-arming while still active.
        assert!(bank.arm_monitor(cfg).is_err());

        // Check chronological register order: CONFIG, ADDRL, ADDRH, DATA writes & readbacks
        // strictly before MON_ARM write.
        let row = G2CF_MON_BASE as usize;
        let ops = bank.backend().ops.borrow().clone();
        let arm_pos = ops
            .iter()
            .position(|op| matches!(op, Sm2Op::Write { word_off, .. } if *word_off == MON_ARM_WORD_BASE + row))
            .unwrap();
        for &base in &[
            MON_CONFIG_WORD_BASE,
            MON_PAY_ADDRL_WORD_BASE,
            MON_PAY_ADDRH_WORD_BASE,
            MON_PAY_DATA_WORD_BASE,
        ] {
            let w_pos = ops
                .iter()
                .position(|op| matches!(op, Sm2Op::Write { word_off, .. } if *word_off == base + row))
                .unwrap();
            let r_pos = ops
                .iter()
                .position(|op| matches!(op, Sm2Op::Read { word_off, .. } if *word_off == base + row))
                .unwrap();
            assert!(w_pos < r_pos && r_pos < arm_pos);
        }

        // Increment SOB 0 to 1 (< target 2): must NOT fire yet.
        bank.write_sob(0, SOB_ADD_ONE).unwrap();
        assert_eq!(bank.read_sob(3).unwrap(), 0);
        assert_eq!(bank.read_mon_status(0).unwrap() & 1, 1);

        // Increment SOB 0 to 2 (== target 2): fires exact +1 to SOB 3 and auto-disarms!
        bank.write_sob(0, SOB_ADD_ONE).unwrap();
        assert_eq!(bank.read_sob(3).unwrap(), 1);
        assert_eq!(bank.read_mon_status(0).unwrap() & 1, 0);
        assert_eq!(
            bank.backend().axi_writes,
            vec![AxiWrite {
                row,
                addr: dst_sob3,
                data: SOB_ADD_ONE
            }]
        );
        assert!(bank.backend().faults.is_empty());
        // Already fired -> retire_armed_monitors does 0 teardown writes.
        assert_eq!(bank.retire_armed_monitors().unwrap(), 0);
    }

    /// Proves that a corrupted payload address readback aborts BEFORE `MON_ARM` is ever written.
    #[test]
    fn arm_monitor_aborts_before_mon_arm_if_readback_corrupted() {
        let mut fake = FakeSm2::new(MUTUAL_HW_MASK);
        fake.corrupt_addrl_readback = Some(0);
        let mut bank = Sm2Bank::new(fake, 5, MUTUAL_HW_MASK).unwrap();
        let cfg = MonitorArmConfig {
            mon_idx: 0,
            sob_idx: 0,
            target: 1,
            dst_lbw64: compute_edma_fence3_addrs()[0],
            payload_data: 1,
            retire_by_firing: true,
        };
        assert!(bank.arm_monitor(cfg).is_err());
        assert_eq!(bank.backend().mon_arm_write_count(), 0);
        assert!(bank.backend().faults.is_empty());
        assert!(bank.backend().active_monitor_rows().is_empty());
    }

    /// Exercises EVERY teardown exit path: normal completion, early stop with `MON_STATUS`
    /// disarm, defensive fallback when `MON_STATUS` write is ignored, parked `CP_FENCE3`
    /// retirement by firing, and automatic `Drop` cleanup on error/early-return unwind.
    #[test]
    fn teardown_exit_paths_cover_normal_error_early_stop_and_fallback_fire() {
        // Path A: Early stop with `retire_by_firing = false` -> disarms via MON_STATUS=0x200
        // with ZERO AXI writes and ZERO teardown MON_ARM writes.
        {
            let mut bank = Sm2Bank::new(FakeSm2::new(MUTUAL_HW_MASK), 5, MUTUAL_HW_MASK).unwrap();
            let dst_sob3 = bank.sob_lbw64(3).unwrap();
            bank.arm_monitor(MonitorArmConfig {
                mon_idx: 2,
                sob_idx: 1,
                target: 1,
                dst_lbw64: dst_sob3,
                payload_data: SOB_ADD_ONE,
                retire_by_firing: false,
            })
            .unwrap();
            assert_eq!(bank.backend().mon_arm_write_count(), 1);
            assert_eq!(bank.retire_armed_monitors().unwrap(), 1);
            assert_eq!(bank.backend().mon_arm_write_count(), 1); // NO MON_ARM at teardown!
            assert!(bank.backend().axi_writes.is_empty());
            assert!(bank.backend().faults.is_empty());
            assert!(bank.backend().active_monitor_rows().is_empty());
            bank.audit_monitors_idle().unwrap();
        }

        // Path B: Defensive fallback when `MON_STATUS` write is ignored by HW -> fires
        // watched SOB while valid live target is open, leaving 0 active monitors and 0 faults.
        {
            let mut fake = FakeSm2::new(MUTUAL_HW_MASK);
            fake.mon_status_write_ignored = true;
            let mut bank = Sm2Bank::new(fake, 5, MUTUAL_HW_MASK).unwrap();
            let dst_sob3 = bank.sob_lbw64(3).unwrap();
            bank.arm_monitor(MonitorArmConfig {
                mon_idx: 3,
                sob_idx: 1,
                target: 1,
                dst_lbw64: dst_sob3,
                payload_data: SOB_ADD_ONE,
                retire_by_firing: false,
            })
            .unwrap();
            assert_eq!(bank.retire_armed_monitors().unwrap(), 1);
            assert_eq!(bank.backend().mon_arm_write_count(), 1);
            assert_eq!(bank.read_sob(3).unwrap(), 1);
            assert!(bank.backend().faults.is_empty());
            assert!(bank.backend().active_monitor_rows().is_empty());
        }

        // Path C: Mid-step / peer-timeout error exit with 5 parked compute_edma CP_FENCE3
        // monitors (`retire_by_firing = true`) + 1 owned NIC QMAN CP_FENCE3 monitor
        // (`retire_by_firing = false` — disarmed silently via MON_STATUS=0x200 + MON_CONFIG=0
        // so ZERO wire packets are released during error teardown!).
        {
            let mut bank = Sm2Bank::new(FakeSm2::new(MUTUAL_HW_MASK), 0, MUTUAL_HW_MASK).unwrap();
            for (m, &addr) in compute_edma_fence3_addrs().iter().enumerate() {
                bank.arm_monitor(MonitorArmConfig {
                    mon_idx: m as u32,
                    sob_idx: 1,
                    target: 1,
                    dst_lbw64: addr,
                    payload_data: 1,
                    retire_by_firing: true,
                })
                .unwrap();
            }
            let nic19 = nic_qman_fence3_addr(19).unwrap();
            bank.arm_monitor(MonitorArmConfig {
                mon_idx: 5,
                sob_idx: 0,
                target: 5,
                dst_lbw64: nic19,
                payload_data: 1,
                retire_by_firing: false,
            })
            .unwrap();
            assert_eq!(bank.backend().mon_arm_write_count(), 6);
            // Early error/stop before peer sends anything:
            let retired = bank.retire_armed_monitors().unwrap();
            assert!(retired >= 1);
            assert_eq!(bank.backend().mon_arm_write_count(), 6); // ZERO teardown MON_ARM writes!
            // Only the 5 local compute_edma fences fired; ZERO writes to nic19!
            assert_eq!(bank.backend().axi_writes.len(), 5);
            assert!(
                !bank.backend().axi_writes.iter().any(|w| w.addr == nic19),
                "error teardown must NEVER write NIC CP_FENCE3 {nic19:#x}"
            );
            assert!(bank.backend().faults.is_empty());
            assert!(bank.backend().active_monitor_rows().is_empty());
            bank.clear_all_sobs().unwrap();
            bank.audit_monitors_idle().unwrap();
        }

        // Path D: Uncaught error / SIGTERM unwind triggering `Drop` directly!
        {
            use std::cell::RefCell;
            use std::rc::Rc;
            struct SharedFake(Rc<RefCell<FakeSm2>>);
            impl Sm2Backend for SharedFake {
                fn read_word(&self, word_off: usize) -> u32 {
                    self.0.borrow().read_word(word_off)
                }
                fn write_word(&mut self, word_off: usize, val: u32) {
                    self.0.borrow_mut().write_word(word_off, val);
                }
            }
            let shared = Rc::new(RefCell::new(FakeSm2::new(MUTUAL_HW_MASK)));
            {
                let mut bank =
                    Sm2Bank::new(SharedFake(shared.clone()), 5, MUTUAL_HW_MASK).unwrap();
                bank.arm_monitor(MonitorArmConfig {
                    mon_idx: 0,
                    sob_idx: 0,
                    target: 1,
                    dst_lbw64: compute_edma_fence3_addrs()[0],
                    payload_data: 1,
                    retire_by_firing: true,
                })
                .unwrap();
                // Drop `bank` without calling `retire_armed_monitors()` explicitly!
            }
            let fake = shared.borrow();
            assert_eq!(fake.mon_arm_write_count(), 1);
            assert!(fake.faults.is_empty());
            assert!(fake.active_monitor_rows().is_empty());
            assert_eq!(fake.axi_writes.len(), 1);
        }
    }

    /// Mechanical source audit proving:
    /// 1. Outside `sm2.rs`, NO production file in `runtime/collective/` references `0xe000`,
    ///    `MON_ARM`, `disarm_monitor`, or raw `sm2_objs`; the isolated single-card `qprobe.rs`
    ///    probe never performs direct SM2 register writes (`0xe000`, `disarm_monitor`,
    ///    `sm2_objs`, `write_word`).
    /// 2. Inside `sm2.rs`, `MON_ARM_WORD_BASE` is written in exactly ONE non-test place
    ///    (`Sm2Bank::arm_monitor`).
    #[test]
    fn source_audit_proves_single_mon_arm_gateway_on_host() {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let coll_dir = manifest_dir.join("src/runtime/collective");
        for entry in std::fs::read_dir(&coll_dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                continue;
            }
            let fname = path.file_name().unwrap().to_str().unwrap();
            let text = std::fs::read_to_string(&path).unwrap();
            if fname == "sm2.rs" {
                let prod = text.split("#[cfg(test)]\npub mod tests").next().unwrap();
                let arm_writes = prod.matches("write_word(MON_ARM_WORD_BASE").count();
                assert_eq!(
                    arm_writes, 1,
                    "sm2.rs must have exactly ONE MON_ARM write site, found {arm_writes}"
                );
                continue;
            }
            if fname == "qprobe.rs" {
                for forbidden in ["0xe000", "disarm_monitor", "sm2_objs", "write_word"] {
                    assert!(
                        !text.contains(forbidden),
                        "qprobe.rs must not directly write SM2 ('{forbidden}') — all host SM2 access goes through sm2.rs"
                    );
                }
                continue;
            }
            for forbidden in ["0xe000", "MON_ARM", "disarm_monitor", "sm2_objs"] {
                assert!(
                    !text.contains(forbidden),
                    "{fname} must not contain '{forbidden}' — all SM2 access goes through sm2.rs"
                );
            }
            // Enforce single shared SOB encoder: no hand-written SOB add/sub constants
            // in production code of runtime/collective/*.rs (`exchange_model.rs` is test-only).
            if fname != "exchange_model.rs" {
                let prod = text.split("#[cfg(test)]").next().unwrap();
                for raw_sob in ["0x8000_0001", "0x8000_ffff", "0x8000_7fff"] {
                    assert!(
                        !prod.contains(raw_sob),
                        "{fname} must use g2cf_proto::network::sm2::{{SOB_ADD_ONE, SOB_SUB_ONE, sob_add, sob_sub}} instead of literal '{raw_sob}'"
                    );
                }
            }
        }
    }

    /// Strict idle/armed `MON_STATUS` validation matching Tier A HL-225 silicon:
    /// - Idle MUST equal exact `0x0` or `0x200` (`PROT` only, left by an on-card QMAN arm).
    /// - Armed single-SOB monitor MUST equal exact `1 | (mask << 1)` (`0x1fd` for SOB 512,
    ///   `0x1fb` for SOB 513, etc.).
    ///
    /// Refuses `VALID=1`, `PENDING!=0`, `PRIV=1` (`0x400`), wrong-SOB masks,
    /// and every reserved bit (`31:11`).
    #[test]
    fn audit_and_arm_reject_unexpected_mon_status_bits_and_require_exact_masks() {
        let bank = Sm2Bank::new(FakeSm2::new(MUTUAL_HW_MASK), 0, MUTUAL_HW_MASK).unwrap();
        let st = bank.audit_monitors_idle().unwrap();
        assert!(st.iter().all(|&v| v == MON_STATUS_IDLE));

        for bad in [
            0x1u32,       // VALID=1, PENDING=0
            0x2,          // PENDING=1
            0x1fd,        // armed mon0
            0x1fe,        // PENDING=0xff, VALID=0
            0x201,        // VALID=1 | PROT=1
            0x400,        // PRIV=1
            0x600,        // PRIV=1 | PROT=1
            0x800,        // reserved bit 11
            0xdead_0000,  // upper reserved garbage
            0xffff_fe00,  // all upper bits set, valid/pending=0
        ] {
            let mut fake = FakeSm2::new(MUTUAL_HW_MASK);
            fake.status[(G2CF_MON_BASE + 3) as usize] = bad;
            let mut bank = Sm2Bank::new(fake, 0, MUTUAL_HW_MASK).unwrap();
            assert!(
                bank.audit_monitors_idle().is_err(),
                "audit_monitors_idle must reject MON_STATUS={bad:#x}"
            );
            let dst = bank.sob_lbw64(3).unwrap();
            assert!(
                bank.arm_monitor(MonitorArmConfig {
                    mon_idx: 3,
                    sob_idx: 0,
                    target: 1,
                    dst_lbw64: dst,
                    payload_data: SOB_ADD_ONE,
                    retire_by_firing: false,
                })
                .is_err(),
                "arm_monitor must reject MON_STATUS={bad:#x}"
            );
            assert_eq!(bank.backend().mon_arm_write_count(), 0);
        }

        // Exact armed values per watched SOB: SOB 512 -> 0x1fd (host) / 0x3fd (queue),
        // SOB 513 -> 0x1fb (host) / 0x3fb (queue), SOB 519 -> 0xff (host) / 0x2ff (queue).
        assert_eq!(expected_armed_mon_status(0), 0x1fd);
        assert_eq!(expected_armed_mon_status(1), 0x1fb);
        assert_eq!(expected_armed_mon_status(7), 0x0ff);
        assert!(is_mon_status_armed_for_sob(0x1fd, 0));
        assert!(is_mon_status_armed_for_sob(0x3fd, 0));
        assert!(is_mon_status_armed_for_sob(0x1fb, 1));
        assert!(is_mon_status_armed_for_sob(0x3fb, 1));
        // Wrong-SOB mask, loose 0x1, idle 0x0/0x200, PROT-without-pending 0x201, PRIV, and reserved bits ALL refused!
        assert!(!is_mon_status_armed_for_sob(0x1fb, 0));
        assert!(!is_mon_status_armed_for_sob(0x3fb, 0));
        assert!(!is_mon_status_armed_for_sob(0x1fd, 1));
        assert!(!is_mon_status_armed_for_sob(0x3fd, 1));
        assert!(!is_mon_status_armed_for_sob(0x1, 0));
        assert!(!is_mon_status_armed_for_sob(0x201, 0));
        assert!(!is_mon_status_armed_for_sob(0x0, 0));
        assert!(!is_mon_status_armed_for_sob(0x200, 0));
        assert!(!is_mon_status_armed_for_sob(0x5fd, 0));
        assert!(!is_mon_status_armed_for_sob(0x7fd, 0));
        assert!(!is_mon_status_armed_for_sob(0x9fd, 0));
    }

    /// Exercises the exact Step 2 `--with-monitor` sequence against the HL-225-calibrated
    /// `FakeSm2` model, proving exact `0x0 -> 0x1fd -> 0x0` (mon0 fired) and
    /// `0x0 -> 0x1fb -> after_wr=0x0 -> final=0x0` (`fallback=false`, `sob3=1`, mon1 disarmed).
    #[test]
    fn single_card_monitor_sequence_matches_hl225_exact_mon_status() {
        let mut bank = Sm2Bank::new(FakeSm2::new(MUTUAL_HW_MASK), 0, MUTUAL_HW_MASK).unwrap();
        bank.audit_monitors_idle().unwrap();

        let dst_sob3 = bank.sob_lbw64(3).unwrap();
        // Test 1: arm mon 0 (SOB 512, mask=0xfe) -> exact 0x1fd -> fire SOB 0 -> SOB 3=1 & 0x0.
        bank.arm_monitor(MonitorArmConfig {
            mon_idx: 0,
            sob_idx: 0,
            target: 1,
            dst_lbw64: dst_sob3,
            payload_data: SOB_ADD_ONE,
            retire_by_firing: false,
        })
        .unwrap();
        let st_armed = bank.read_mon_status(0).unwrap();
        assert_eq!(st_armed, 0x1fd);
        assert!(is_mon_status_armed_for_sob(st_armed, 0));
        bank.write_sob(0, SOB_ADD_ONE).unwrap();
        assert_eq!(bank.read_sob(3).unwrap(), 1);
        assert_eq!(bank.read_mon_status(0).unwrap(), 0x0);

        // Test 2: arm mon 1 (SOB 513, mask=0xfd) -> exact 0x1fb -> retire via MON_STATUS=0x200
        // without firing -> after_wr=0x0, fallback=false, final=0x0, sob3 still 1.
        bank.arm_monitor(MonitorArmConfig {
            mon_idx: 1,
            sob_idx: 1,
            target: 1,
            dst_lbw64: dst_sob3,
            payload_data: SOB_ADD_ONE,
            retire_by_firing: false,
        })
        .unwrap();
        assert_eq!(bank.read_mon_status(1).unwrap(), 0x1fb);
        assert!(is_mon_status_armed_for_sob(
            bank.read_mon_status(1).unwrap(),
            1
        ));
        let reports = bank.retire_armed_monitors_detailed().unwrap();
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].mon_idx, 1);
        assert_eq!(reports[0].before, 0x1fb);
        assert_eq!(reports[0].after_status_write, Some(0x0));
        assert!(!reports[0].fired_fallback);
        assert_eq!(reports[0].final_status, 0x0);
        assert_eq!(bank.read_sob(3).unwrap(), 1);
        bank.audit_monitors_idle().unwrap();
        assert!(bank.backend().faults.is_empty());
    }

    /// Regression test for the Stage 5 `midstep-allreduce` teardown finding:
    /// 1. `arm_monitor()` MUST refuse `retire_by_firing: true` on any NIC QMAN `CP_FENCE3`
    ///    target so error teardown can never fire a parked wire packet.
    /// 2. With `retire_by_firing: false`, error teardown disarms the NIC fence monitor via
    ///    `MON_STATUS=0x200` + `MON_CONFIG=0` with ZERO writes to `nic_qman_fence3_addr` and
    ///    ZERO writes to `SOB_PHASE1`.
    #[test]
    fn nic_fence_monitor_refuses_retire_by_firing_and_disarms_without_sending() {
        let mut bank = Sm2Bank::new(FakeSm2::new(MUTUAL_HW_MASK), 5, MUTUAL_HW_MASK).unwrap();
        let nic19 = nic_qman_fence3_addr(19).unwrap();

        // Refuses `retire_by_firing: true` before writing ANY register.
        let err = bank
            .arm_monitor(MonitorArmConfig {
                mon_idx: 0,
                sob_idx: 0,
                target: 5,
                dst_lbw64: nic19,
                payload_data: 1,
                retire_by_firing: true,
            })
            .unwrap_err();
        assert!(err.to_string().contains("retire_by_firing=true"));
        assert_eq!(bank.backend().mon_arm_write_count(), 0);

        // Accepts `retire_by_firing: false` and disarms cleanly without releasing the parked send.
        bank.arm_monitor(MonitorArmConfig {
            mon_idx: 0,
            sob_idx: 0,
            target: 5,
            dst_lbw64: nic19,
            payload_data: 1,
            retire_by_firing: false,
        })
        .unwrap();
        let reports = bank.retire_armed_monitors_detailed().unwrap();
        assert_eq!(reports.len(), 1);
        assert!(!reports[0].fired_fallback);
        assert_eq!(reports[0].final_status, 0x0);
        assert!(
            bank.backend().axi_writes.is_empty(),
            "disarming NIC fence monitor must produce ZERO writes to NIC CP_FENCE3"
        );
        assert_eq!(bank.read_sob(0).unwrap(), 0, "SOB_PHASE1 must stay 0");
        bank.audit_monitors_idle().unwrap();
    }

    #[test]
    fn fired_qman_armed_monitor_is_idle_with_prot_and_other_residue_fails() {
        for (residue, clean) in [(0x200, true), (0x400, false), (0x600, false)] {
            let mut bank = Sm2Bank::new(FakeSm2::new(MUTUAL_HW_MASK), 0, MUTUAL_HW_MASK).unwrap();
            bank.configure_monitor_unarmed(MonitorArmConfig {
                mon_idx: 0,
                sob_idx: 0,
                target: 1,
                dst_lbw64: nic_qman_fence3_addr(19).unwrap(),
                payload_data: 1,
                retire_by_firing: false,
            })
            .unwrap();
            bank.backend.status[G2CF_MON_BASE as usize] = residue;
            assert_eq!(bank.retire_armed_monitors().is_ok(), clean, "{residue:#x}");
            assert_eq!(bank.audit_monitors_idle().is_ok(), clean, "{residue:#x}");
            assert!(bank.backend().axi_writes.is_empty());
        }
    }

    #[test]
    fn configure_monitor_unarmed_writes_payload_without_arming() {
        let mut bank = Sm2Bank::new(FakeSm2::new(MUTUAL_HW_MASK), 0, MUTUAL_HW_MASK).unwrap();
        let nic19 = nic_qman_fence3_addr(19).unwrap();

        let arm_word = bank
            .configure_monitor_unarmed(MonitorArmConfig {
                mon_idx: 0,
                sob_idx: 0,
                target: 1,
                dst_lbw64: nic19,
                payload_data: 1,
                retire_by_firing: false,
            })
            .unwrap();
        // SOB 512: group = 64 (0x40), mask = 0xfe, target = 1 -> (1<<17) | (0xfe<<8) | 0x40.
        assert_eq!(arm_word, (1 << 17) | (0xfe << 8) | 64);
        assert_eq!(bank.backend().mon_arm_write_count(), 0);
        assert_eq!(bank.read_mon_status(0).unwrap(), 0x0);
        assert_eq!(bank.armed_count(), 1);
        assert!(bank.retire_armed_monitors_detailed().unwrap().is_empty());
        bank.audit_monitors_idle().unwrap();
    }

    #[test]
    fn unified_net_layout_owns_frozen_768_ranges_disjoint_from_compute() {
        let mut fake = FakeSm2::new(MUTUAL_HW_MASK);
        // Allowlist the frozen g2cf_net_sos range in the fake AXI checker too.
        for idx in 0..G2CF_NET_SOB_COUNT {
            fake.allowed_axi_targets
                .insert(SM2_BASE + 4 * u64::from(G2CF_NET_SOB_BASE + idx));
        }
        let mut bank =
            Sm2Bank::new_with_layout(fake, 0, MUTUAL_HW_MASK, Sm2PoolLayout::UnifiedNet).unwrap();
        assert_eq!(bank.sob_lbw(0).unwrap(), 0xfc50_0c00); // SOB 768
        assert_eq!(bank.sob_lbw(24).unwrap(), 0xfc50_0c60); // trig[0][0] = SOB 792
        assert_eq!(bank.sob_lbw(33).unwrap(), 0xfc50_0c84); // arr[0] = SOB 801
        assert_eq!(bank.sob_lbw(63).unwrap(), 0xfc50_0cfc); // SOB 831
        assert!(bank.sob_lbw(64).is_err());

        // All 48 network monitors (768..=815) start idle; arming port 19 monitor (row 787)
        // watching trig[0][0] (SOB 792 -> offset 24) produces exact host/queue armed states.
        assert_eq!(bank.audit_pool_monitors_idle().unwrap().len(), 48);
        let nic19 = nic_qman_fence3_addr(19).unwrap();
        let arm = bank
            .configure_monitor_unarmed(MonitorArmConfig {
                mon_idx: 19, // row 768 + 19 = 787
                sob_idx: 24, // SOB 768 + 24 = 792 (trig[0][0])
                target: 1,
                dst_lbw64: nic19,
                payload_data: 1,
                retire_by_firing: false,
            })
            .unwrap();
        // SOB 792: group = 99 (0x63), bit = 0 (mask = 0xfe), target = 1.
        assert_eq!(arm, (1 << 17) | (0xfe << 8) | 99);
        assert!(is_mon_status_armed_for_id(0x1fd, 792));
        assert!(is_mon_status_armed_for_id(0x3fd, 792));
        // Compute SM2 monitors (640..663) and SOBs (512..519) remain completely untouched.
        assert_eq!(bank.backend().status[G2CF_MON_BASE as usize], 0x0);
        assert_eq!(bank.backend().sob[512], 0);
        bank.audit_pool_monitors_idle().unwrap();
    }

    #[test]
    fn fake_sm2_detects_sob_overflow_underflow_and_0x8000_7fff_card_reset() {
        let mut bank = Sm2Bank::new(FakeSm2::new(MUTUAL_HW_MASK), 0, MUTUAL_HW_MASK).unwrap();
        // 0 + 1 - 1 -> 0 with zero faults.
        bank.write_sob(0, SOB_ADD_ONE).unwrap();
        assert_eq!(bank.read_sob(0).unwrap(), 1);
        bank.write_sob(0, SOB_SUB_ONE).unwrap();
        assert_eq!(bank.read_sob(0).unwrap(), 0);
        assert!(bank.backend().faults.is_empty());

        // Underflow (0 - 1) -> SM2_AXI_ERROR_RESPONSE card reset fault!
        bank.write_sob(0, SOB_SUB_ONE).unwrap();
        assert!(matches!(
            bank.backend().faults.as_slice(),
            [Sm2AxiFault::SobCardReset {
                sob_id: 512,
                err: SobHwError::Underflow { current: 0, delta: -1, result: -1 },
                ..
            }]
        ));

        // 0x8000_7fff (+32,767) on SOB=1 -> Overflow card reset fault!
        let mut bank2 = Sm2Bank::new(FakeSm2::new(MUTUAL_HW_MASK), 0, MUTUAL_HW_MASK).unwrap();
        bank2.write_sob(1, SOB_ADD_ONE).unwrap();
        bank2.write_sob(1, 0x8000_7fff).unwrap();
        assert!(matches!(
            bank2.backend().faults.as_slice(),
            [Sm2AxiFault::SobCardReset {
                sob_id: 513,
                raw: 0x8000_7fff,
                err: SobHwError::Overflow { current: 1, delta: 32_767, result: 32_768 },
            }]
        ));

        // Malformed word refused before hardware write.
        assert!(bank2.write_sob(1, 0x8001_0001).is_err());
        assert!(bank2.write_sob(1, 0x0000_8000).is_err());
    }

    #[test]
    fn retire_nic_monitors_only_disarms_nic_without_touching_compute_waiter() {
        let mut fake = FakeSm2::new(MUTUAL_HW_MASK);
        for idx in 0..G2CF_NET_SOB_COUNT {
            fake.allowed_axi_targets
                .insert(SM2_BASE + 4 * u64::from(G2CF_NET_SOB_BASE + idx));
        }
        let mut bank =
            Sm2Bank::new_with_layout(fake, 0, MUTUAL_HW_MASK, Sm2PoolLayout::UnifiedNet).unwrap();
        let nic19 = nic_qman_fence3_addr(19).unwrap();
        let edma0 = compute_edma_fence3_addrs()[0];

        // Arm both a NIC monitor (row 787) and a compute_edma waiter monitor (row 793).
        bank.arm_monitor(MonitorArmConfig {
            mon_idx: 19,
            sob_idx: 24,
            target: 1,
            dst_lbw64: nic19,
            payload_data: 1,
            retire_by_firing: false,
        })
        .unwrap();
        bank.arm_monitor(MonitorArmConfig {
            mon_idx: 25,
            sob_idx: 33,
            target: 3,
            dst_lbw64: edma0,
            payload_data: 1,
            retire_by_firing: true,
        })
        .unwrap();

        // teardown disarms ONLY the NIC monitor silently (zero AXI writes!),
        // leaving the compute_edma waiter monitor armed so an arr SOB write drains compute.
        assert_eq!(bank.retire_nic_monitors_only().unwrap(), 1);
        assert!(is_mon_status_idle(bank.read_mon_status(19).unwrap()));
        assert!(!is_mon_status_idle(bank.read_mon_status(25).unwrap()));
        assert!(bank.backend().axi_writes.is_empty());
        assert_eq!(bank.armed_count(), 1);

        // Now raising arr[0] fires ONLY the compute_edma waiter monitor!
        bank.write_sob(33, 3).unwrap();
        assert!(is_mon_status_idle(bank.read_mon_status(25).unwrap()));
        assert_eq!(bank.backend().axi_writes.len(), 1);
        assert_eq!(bank.backend().axi_writes[0].addr, edma0);
        assert_eq!(bank.retire_armed_monitors().unwrap(), 0);
        bank.audit_pool_monitors_idle().unwrap();
    }
}
