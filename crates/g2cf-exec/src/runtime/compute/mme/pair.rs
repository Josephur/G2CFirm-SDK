// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::packets::dag::DagCompactPlan;
use crate::runtime::control::Mme;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;
pub(in crate::runtime) mod profiles;
mod reader;
mod refusal;
pub(in crate::runtime) mod reports;
use reader::Reader;
pub(in crate::runtime) use refusal::Passed;
pub use refusal::{RouteFault, RouteRefusal};
pub use reports::{MME_REPORT_LIMIT, MmeReportPending};

type Cores = [G2cfMmeCtrlV1; 2];

const REPORT_CAPS: u32 = CAP_ALL | report::CAP_REPORTS;
pub(in crate::runtime) const CAP_V1: u32 =
    CAP_PASSTHROUGH | CAP_INDIRECT_V1 | CAP_COND_SKIP | CAP_FP8_BIAS | CAP_ROUTER_IDX;
pub(in crate::runtime) const PROFILE_CAPS: u32 = REPORT_CAPS | profile::CAP_PROFILES;
pub(in crate::runtime) const SRAM_B_CAPS: u32 =
    PROFILE_CAPS | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES;
/// Additions that older images of the same kind do not report.
pub(in crate::runtime) const LATER_CAPS: u32 = CAP_COMPACT_EARLY_END | CAP_COMPACT_ROWS_128;

fn window(c: &G2cfMmeCtrlV1) -> [u32; 3] {
    [c.win_msb, c.win_lsb, c.win_ofs]
}

pub(in crate::runtime) fn validate_v1_pair(
    cores: &[G2cfMmeCtrlV1; 2],
) -> std::result::Result<(), u32> {
    for (engine, ctrl) in cores.iter().enumerate() {
        if ctrl.magic != G2CF_MME_MAGIC
            || ctrl.abi_version != G2CF_MME_ABI_VERSION
            || ctrl.state != STATE_RUN
            || ctrl.caps & CAP_V1 != CAP_V1
            || ctrl.cfg_seq != ctrl.ack_seq
        {
            return Err(FAULT_BAD_MODE);
        }
        if ctrl.fault_code != FAULT_NONE {
            return Err(ctrl.fault_code);
        }
        if ctrl.ack_status != FAULT_NONE {
            return Err(ctrl.ack_status);
        }
        if ctrl.engine_index != engine as u32
            || mme_engine_index_from_arc_num(ctrl.arc_num) != Some(engine as u32)
        {
            return Err(FAULT_BAD_ARC_NUM);
        }
    }
    Ok(())
}

fn check_pair_with(
    validate: fn(&[G2cfMmeCtrlV1; 2]) -> std::result::Result<(), u32>,
    cores: Cores,
    cfg: G2cfMmeCtrlV1,
    boot: Cores,
) -> Result<()> {
    validate(&cores).map_err(|e| format!("MME negotiation fault {e}: {cores:#x?}"))?;
    let win = validate_ctrl_config(&cfg).map_err(fault)?;
    for (c, initial) in cores.iter().zip(boot) {
        let expected = win
            .as_ref()
            .map_or(window(&initial), |w| [w.win_msb, w.win_lsb, w.win_ofs]);
        if c.caps != cores[0].caps
            || c.caps != initial.caps
            || window(c) != expected
            || c.to_le_bytes()[0x20..0x48] != cfg.to_le_bytes()[0x20..0x48]
            || c.sync_sob_lbu_addr != cfg.sync_sob_lbu_addr
        {
            return Err(format!("MME control readback mismatch {c:#x?}").into());
        }
    }
    Ok(())
}

fn check_pair(layout: MmeLayout, cores: Cores, cfg: G2cfMmeCtrlV1, boot: Cores) -> Result<()> {
    let check = match layout {
        MmeLayout::Original => validate_v2_pair,
        MmeLayout::Compact => validate_compact_pair,
    };
    check_pair_with(check, cores, cfg, boot)
}

pub(super) fn check_v1_pair(cores: Cores, cfg: G2cfMmeCtrlV1, boot: Cores) -> Result<()> {
    check_pair_with(validate_v1_pair, cores, cfg, boot)
}

pub(in crate::runtime) fn check_activation(
    before: [G2cfMmeCtrlV1; 2],
    after: [G2cfMmeCtrlV1; 2],
    reset: bool,
) -> Result<()> {
    for (a, b) in before.iter().zip(after) {
        let expected = if reset { 0 } else { a.wd_seq };
        if b.wd_seq != expected
            || b.patched_count != a.patched_count
            || b.skipped_count != a.skipped_count
            || b.passthrough_count != a.passthrough_count
        {
            return Err(
                format!("MME cursor or counters changed during activation {a:?} -> {b:?}").into(),
            );
        }
    }
    Ok(())
}

pub(super) fn counters(
    before: Cores,
    after: Cores,
    slots: u32,
    active: u32,
    trains: u32,
) -> Result<()> {
    for (a, b) in before.iter().zip(after) {
        if b.wd_seq != slots
            || b.patched_count.wrapping_sub(a.patched_count) != active * trains
            || b.skipped_count.wrapping_sub(a.skipped_count) != (slots - active) * trains
            || b.passthrough_count != a.passthrough_count
        {
            return Err(format!("ARC {} counters {a:?} -> {b:?}", b.arc_num).into());
        }
    }
    Ok(())
}

pub(in crate::runtime) fn check_dag_counters(
    before: Cores,
    after: Cores,
    plan: Option<&DagCompactPlan>,
    stock_mme_wds: u32,
) -> Result<(u32, u32, u32)> {
    if plan.is_some_and(|p| p.compact_wds.checked_add(p.passthrough_wds) != Some(p.total_mme_wds)) {
        return Err("inconsistent Compact WD totals".into());
    }
    check_progress(
        before,
        after,
        plan.map(|p| (p.resets_wd_seq, p.compact_wds, p.passthrough_wds)),
        stock_mme_wds,
    )
}

// The activation baseline is unchanged until the complete graph drains.
// Intermediate windows use the same exact checks with cumulative WD totals.
pub(in crate::runtime) fn check_progress(
    before: Cores,
    after: Cores,
    compact: Option<(bool, u32, u32)>,
    stock_mme_wds: u32,
) -> Result<(u32, u32, u32)> {
    check_cursors(before, after, compact, stock_mme_wds, 0)
}

// A DAG has a trailing zero-WD signal ECB. A V5 step ends on its
// final real dispatch and leaves that dispatch's WD count visible.
pub(in crate::runtime) fn check_cursors(
    before: Cores,
    after: Cores,
    compact: Option<(bool, u32, u32)>,
    stock_mme_wds: u32,
    reset_cursor: u32,
) -> Result<(u32, u32, u32)> {
    let mut totals = [(0u32, 0u32, 0u32); 2];
    for (i, (a, b)) in before.iter().zip(after).enumerate() {
        let patched = b.patched_count.wrapping_sub(a.patched_count);
        let skipped = b.skipped_count.wrapping_sub(a.skipped_count);
        let passthrough = b.passthrough_count.wrapping_sub(a.passthrough_count);
        match compact {
            Some((reset, routed, bypass)) => {
                let expected_wd_seq = if reset {
                    reset_cursor
                } else {
                    a.wd_seq
                        .checked_add(routed)
                        .and_then(|v| v.checked_add(bypass))
                        .ok_or("unreset Compact cursor wrap")?
                };
                if b.wd_seq != expected_wd_seq
                    || patched.checked_add(skipped) != Some(routed)
                    || passthrough != bypass
                {
                    return Err(format!(
                        "ARC {} compact DAG counters {a:?} -> {b:?} (expected compact={}, pass={}, wd_seq={expected_wd_seq})",
                        b.arc_num, routed, bypass
                    )
                    .into());
                }
            }
            None => {
                let expected_wd_seq = a.wd_seq.wrapping_add(stock_mme_wds);
                if b.wd_seq != expected_wd_seq
                    || patched != 0
                    || skipped != 0
                    || passthrough != stock_mme_wds
                {
                    return Err(format!(
                        "ARC {} stock DAG counters {a:?} -> {b:?} (expected pass={stock_mme_wds}, wd_seq={expected_wd_seq})",
                        b.arc_num
                    )
                    .into());
                }
            }
        }
        totals[i] = (patched, skipped, passthrough);
    }
    if totals[0] != totals[1] || after[0].wd_seq != after[1].wd_seq {
        return Err(format!(
            "MME ARC 31/32 counter divergence: {:?} vs {:?}",
            totals[0], totals[1]
        )
        .into());
    }
    Ok(totals[0])
}

pub(in crate::runtime) struct Pair {
    // Join before either mapping is released, including on early drop.
    reader: Option<Reader>,
    parallel_window: bool,
    parallel_setup: bool,
    reporter: Option<reports::Reporter>,
    profiles: profiles::Profiles,
    arcs: [Arc<Mutex<Mme>>; 2],
    layout: MmeLayout,
    v1_only: bool,
    boot: Cores,
    config: G2cfMmeCtrlV1,
}

impl Pair {
    pub fn open(dev: &Device, layout: MmeLayout) -> Result<Self> {
        Self::open_inner(dev, layout, false)
    }

    pub fn open_v1(dev: &Device) -> Result<Self> {
        Self::open_inner(dev, MmeLayout::Original, true)
    }

    fn open_inner(dev: &Device, layout: MmeLayout, v1_only: bool) -> Result<Self> {
        let arcs = [Mme::open(dev, 0)?, Mme::open(dev, 1)?];
        let boot = [arcs[0].snapshot()?, arcs[1].snapshot()?];
        let pair = Self {
            reader: None,
            parallel_window: false,
            parallel_setup: false,
            reporter: None,
            profiles: Default::default(),
            arcs: arcs.map(|arc| Arc::new(Mutex::new(arc))),
            layout,
            v1_only,
            boot,
            config: Default::default(),
        };
        pair.check(boot)?;
        std::thread::sleep(Duration::from_millis(1));
        for (a, b) in boot.iter().zip(pair.read()?) {
            if a.heartbeat == b.heartbeat {
                return Err(format!("ARC {} heartbeat stalled", a.arc_num).into());
            }
        }
        println!(
            "MME 31/32 G2M1 ABI 1 caps={:#x} heartbeats advancing",
            boot[0].caps
        );
        Ok(pair)
    }

    fn check(&self, cores: Cores) -> Result<()> {
        if self.v1_only {
            check_v1_pair(cores, self.config, self.boot)
        } else {
            check_pair(self.layout, cores, self.config, self.boot)
        }
    }

    fn arc(&self, i: usize) -> Result<MutexGuard<'_, Mme>> {
        self.arcs[i]
            .lock()
            .map_err(|_| "MME mapping lock poisoned".into())
    }

    fn sync_reader(
        &mut self,
        want_window: bool,
        want_setup: bool,
        cpus: Option<usize>,
    ) -> Result<()> {
        if want_window || want_setup {
            if self.reader.is_none() {
                let arc = self.arcs[1].clone();
                self.reader = Some(match cpus {
                    Some(n) => Reader::start_with_cpus(arc, n)?,
                    None => Reader::start(arc)?,
                });
            }
        } else {
            self.reader = None;
        }
        self.parallel_window = want_window;
        self.parallel_setup = want_setup;
        Ok(())
    }

    pub fn set_parallel_readback(&mut self, enabled: bool) -> Result<()> {
        if enabled && self.reports_enabled() {
            return Err("disable MME completion reports first".into());
        }
        self.sync_reader(enabled, self.parallel_setup, None)
    }

    pub fn set_parallel_setup_readback(&mut self, enabled: bool) -> Result<()> {
        self.sync_reader(self.parallel_window, enabled, None)
    }

    /// Join any sleeping MMIO reader and return both window and setup paths
    /// to serial MMIO. Used during taint recovery before serial restore.
    pub fn disable_parallel(&mut self) {
        self.reader = None;
        self.parallel_window = false;
        self.parallel_setup = false;
    }

    fn read_bytes(&mut self, parallel: bool) -> Result<[[u8; G2CF_MME_CTRL_SIZE]; 2]> {
        if parallel {
            let reader = self.reader.as_mut().ok_or("missing MME parallel reader")?;
            reader.both(|| {
                Ok(self.arcs[0]
                    .lock()
                    .map_err(|_| "MME mapping lock poisoned")?
                    .snapshot_bytes())
            })
        } else {
            Ok([self.arc(0)?.snapshot_bytes(), self.arc(1)?.snapshot_bytes()])
        }
    }

    fn decode(bytes: [[u8; G2CF_MME_CTRL_SIZE]; 2]) -> Result<Cores> {
        Ok([
            G2cfMmeCtrlV1::from_le_bytes(&bytes[0]).map_err(|e| e.to_string())?,
            G2cfMmeCtrlV1::from_le_bytes(&bytes[1]).map_err(|e| e.to_string())?,
        ])
    }

    pub fn read(&self) -> Result<Cores> {
        let cores = [self.arc(0)?.snapshot()?, self.arc(1)?.snapshot()?];
        self.check(cores)?;
        Ok(cores)
    }

    /// Read both complete 128-byte control blocks for idle setup or reset
    /// verification. Uses the opt-in sleeping helper when `parallel_setup` is
    /// active, and serial MMIO otherwise. Always joins before returning.
    pub fn read_setup(&mut self) -> Result<Cores> {
        let cores = Self::decode(self.read_bytes(self.parallel_setup)?)?;
        self.check(cores)?;
        Ok(cores)
    }

    // Read both complete control blocks after the exact drain. Attribute only
    // fresh byte acquisition to readback. Configuration and progress checks
    // stay in the enclosing mme_check interval.
    pub fn read_boundary<const PROFILE: bool>(
        &mut self,
        s: &mut Session,
        elapsed: &mut Duration,
        check_sobs: impl FnOnce(&Session) -> Result<Duration>,
    ) -> Result<Cores> {
        if self.reports_enabled() {
            return self.report_boundary(s, PROFILE.then(Instant::now), elapsed, check_sobs);
        }
        check_sobs(s)?;
        let start = PROFILE.then(Instant::now);
        let bytes = self.read_bytes(self.parallel_window)?;
        if let Some(start) = start {
            *elapsed += start.elapsed();
        }
        let cores = Self::decode(bytes)?;
        self.check_drained(cores)?;
        Ok(cores)
    }

    pub(in crate::runtime) fn capabilities(&self) -> u32 {
        self.boot[0].caps
    }

    /// Capabilities of the image kind, the same on every accepted build.
    pub(in crate::runtime) fn kind(&self) -> u32 {
        self.boot[0].caps & !LATER_CAPS
    }

    pub fn active_config(&self) -> G2cfMmeCtrlV1 {
        self.config
    }

    /// True if the active configuration matches `cfg` in all host control
    /// fields (excluding `cfg_seq`).
    pub fn same_active_config(&self, cfg: G2cfMmeCtrlV1) -> bool {
        let cur = self.config.to_le_bytes();
        let want = cfg.to_le_bytes();
        cur[0x24..0x48] == want[0x24..0x48]
            && self.config.sync_sob_lbu_addr == cfg.sync_sob_lbu_addr
    }

    // Called only on a drained stream. Restoration must still publish after
    // a refusal or a partial acknowledgement, even with a latched fault.
    fn apply_inner(&mut self, mut cfg: G2cfMmeCtrlV1, parallel_readback: bool) -> Result<Cores> {
        self.check_owed()?;
        cfg.cfg_seq = self
            .config
            .cfg_seq
            .checked_add(1)
            .ok_or("MME generation exhausted")?;
        validate_ctrl_config(&cfg).map_err(fault)?;
        if self.has_profiles() && cfg.mode != MODE_PASSTHROUGH {
            return Err("evict installed profiles before legacy MME activation".into());
        }
        self.config = cfg;
        for i in 0..2 {
            self.arc(i)?.publish(cfg);
        }
        let start = Instant::now();
        for i in 0..2 {
            let arc = self.arc(i)?;
            // Read once more after the limit, as the host may have paused.
            let mut last = false;
            while arc.ack_seq() != cfg.cfg_seq {
                if last {
                    return Err(format!("MME acknowledgement timeout {:?}", arc.snapshot()?).into());
                }
                last = start.elapsed() > Duration::from_secs(2);
            }
        }
        if cfg.mode == MODE_PASSTHROUGH {
            self.profiles.on_passthrough();
        }
        if parallel_readback {
            self.read_setup()
        } else {
            self.read()
        }
    }

    pub fn apply(&mut self, cfg: G2cfMmeCtrlV1) -> Result<Cores> {
        self.apply_inner(cfg, false)
    }

    pub fn apply_setup(&mut self, cfg: G2cfMmeCtrlV1) -> Result<Cores> {
        self.apply_inner(cfg, self.parallel_setup)
    }

    /// Restore both MME ARCs to `MODE_PASSTHROUGH` (`mode == 0`, `flags == 0`)
    /// and verify original `ARC_REGION6_HBM2` windows and zero faults over
    /// serial MMIO (used for explicit restore, taint recovery, and teardown).
    pub fn restore_passthrough(&mut self) -> Result<Cores> {
        self.apply(G2cfMmeCtrlV1::default())
    }

    /// Restore both MME ARCs to `MODE_PASSTHROUGH` during checked sequence
    /// setup, using parallel setup MMIO readback when opted in.
    pub fn restore_passthrough_setup(&mut self) -> Result<Cores> {
        self.apply_setup(G2cfMmeCtrlV1::default())
    }

    /// Verified idle snapshot for a program without a Compact plan. Leaves
    /// passthrough active unless `keep` retains the current table, which is
    /// only correct for a program without MME descriptors. The returned flag
    /// tells whether this took a handshake.
    pub fn enter_uncompacted(&mut self, prior: Option<Cores>, keep: bool) -> Result<(Cores, bool)> {
        let stock = self.config.mode == MODE_PASSTHROUGH && self.config.flags == 0;
        if !keep && !stock && !self.has_profiles() {
            return Ok((self.restore_passthrough_setup()?, true));
        }
        let cur = prior.map_or_else(|| self.read_setup(), Ok)?;
        if keep || stock {
            return Ok((cur, false));
        }
        Ok((self.deselect_profile(cur)?, true))
    }

    pub fn configured<T>(
        &mut self,
        cfg: G2cfMmeCtrlV1,
        run: impl FnOnce(&Self, Cores) -> Result<T>,
    ) -> Result<T> {
        self.read()?;
        let result = self.apply(cfg).and_then(|before| run(self, before));
        if let Err(e) = self.apply(Default::default()) {
            return Err(format!(
                "MME passthrough restore failed: {e}, prior error: {:?}",
                result.err()
            )
            .into());
        }
        result
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    fn cores(caps: u32) -> Cores {
        [0, 1].map(|engine_index| G2cfMmeCtrlV1 {
            engine_index,
            arc_num: 31 + engine_index,
            magic: G2CF_MME_MAGIC,
            abi_version: 1,
            state: STATE_RUN,
            caps,
            ..Default::default()
        })
    }

    #[test]
    fn require_both_live_capability_masks_and_matching_restore() {
        let old = cores(0xff);
        let new = cores(0x1ff);
        let cfg = G2cfMmeCtrlV1::default();
        assert!(check_pair(MmeLayout::Original, old, cfg, old).is_ok());
        assert!(check_pair(MmeLayout::Compact, old, cfg, old).is_err());
        assert!(check_pair(MmeLayout::Compact, new, cfg, new).is_ok());
        assert!(!MmeLayout::Compact.pins().contains(&LEGACY));
        assert!(MmeLayout::Original.pins().contains(&LEGACY));
        for i in 0..2 {
            for change in [
                |c: &mut G2cfMmeCtrlV1| c.caps &= !CAP_COMPACT_BUCKETS,
                |c: &mut G2cfMmeCtrlV1| c.caps &= !CAP_INDIRECT_V2,
                |c: &mut G2cfMmeCtrlV1| c.mode = MODE_BUCKET_V2,
                |c: &mut G2cfMmeCtrlV1| c.flags = CTRL_FLAG_COMPACT_BUCKETS,
                |c: &mut G2cfMmeCtrlV1| c.fault_code = 1,
                |c: &mut G2cfMmeCtrlV1| c.ack_status = 1,
                |c: &mut G2cfMmeCtrlV1| c.ack_seq = 1,
                |c: &mut G2cfMmeCtrlV1| c.win_lsb = 1,
                |c: &mut G2cfMmeCtrlV1| c.arc_num ^= 1,
                |c: &mut G2cfMmeCtrlV1| c.magic = 0,
            ] {
                let mut bad = new;
                change(&mut bad[i]);
                assert!(check_pair(MmeLayout::Compact, bad, cfg, new).is_err());
            }
        }
    }

    #[test]
    fn reject_matching_but_stale_acknowledgements_and_prefixes() {
        let boot = cores(0x1ff);
        let cfg = G2cfMmeCtrlV1 {
            cfg_seq: 7,
            ..Default::default()
        };
        let before = boot.map(|mut c| {
            c.cfg_seq = 7;
            c.ack_seq = 7;
            c
        });
        let prior = before.map(|mut c| {
            c.wd_seq = 18;
            c.patched_count = 8;
            c.passthrough_count = 10;
            c
        });
        let current = prior.map(|mut c| {
            c.wd_seq = 36;
            c.patched_count = 16;
            c.passthrough_count = 20;
            c
        });
        let validate = |pair| -> Result<()> {
            check_pair(MmeLayout::Compact, pair, cfg, boot)?;
            check_progress(before, pair, Some((false, 16, 20)), 0)?;
            Ok(())
        };
        validate(current).unwrap();
        assert!(validate(prior).is_err());
        for i in 0..2 {
            let mut stale = current;
            stale[i] = prior[i];
            assert!(validate(stale).is_err());
            // An internally consistent reply to an earlier activation
            // cannot satisfy the current request, even at identical totals.
            stale[i] = current[i];
            stale[i].cfg_seq -= 1;
            stale[i].ack_seq -= 1;
            assert!(validate(stale).is_err());
        }
    }

    #[test]
    fn per_core_conservation_across_wrapping_totals() {
        let mut before = cores(CAP_ALL);
        before[0].patched_count = u32::MAX;
        let after = before.map(|mut c| {
            c.patched_count = c.patched_count.wrapping_add(70);
            c.skipped_count = 58;
            c.wd_seq = 64;
            c
        });
        counters(before, after, 64, 35, 2).unwrap();
        for i in 0..2 {
            let mut bad = after;
            bad[i].skipped_count -= 1;
            bad[i].patched_count += 1;
            assert!(counters(before, bad, 64, 35, 2).is_err());
            bad = after;
            bad[i].passthrough_count += 1;
            assert!(counters(before, bad, 64, 35, 2).is_err());
        }
    }

    #[test]
    fn window_progress_tracks_cumulative_work_and_rejects_cursor_wrap() {
        let mut before = cores(CAP_ALL);
        for c in &mut before {
            c.wd_seq = 100;
            c.patched_count = u32::MAX - 5;
        }
        let after = before.map(|mut c| {
            c.patched_count = c.patched_count.wrapping_add(14);
            c.skipped_count = 2;
            c.passthrough_count = 18;
            c.wd_seq += 34;
            c
        });
        let check = |a, b| check_progress(a, b, Some((false, 16, 18)), 0);
        assert_eq!(check(before, after).unwrap(), (14, 2, 18));
        for i in 0..2 {
            let mut bad = after;
            bad[i].patched_count += 1;
            bad[i].skipped_count -= 1;
            assert!(check(before, bad).is_err());
            let mut bad = after;
            bad[i].wd_seq -= 1;
            assert!(check(before, bad).is_err());
        }
        for c in &mut before {
            c.wd_seq = u32::MAX - 33;
        }
        let wrapped = after.map(|mut c| {
            c.wd_seq = 0;
            c
        });
        assert!(check(before, wrapped).is_err());
        // A stock window has no routed cursor to keep, so it may wrap. Both
        // cores must still have passed exactly its descriptors.
        let mut stock = before.map(|mut c| {
            c.wd_seq = 0;
            c.passthrough_count = 34;
            c
        });
        assert!(check_progress(before, stock, Some((false, 0, 34)), 34).is_err());
        assert_eq!(check_progress(before, stock, None, 34).unwrap(), (0, 0, 34));
        stock[1].passthrough_count -= 1;
        assert!(check_progress(before, stock, None, 34).is_err());
    }

    #[test]
    fn dag_counter_conservation_single_multi_and_stock() {
        let dummy_span = crate::arena::Arena::hbm(0x1001_6000_8000_0000, 4096)
            .unwrap()
            .backing();
        let before = cores(CAP_ALL);

        // 1. Single-dispatch Compact DAG (resets_wd_seq = true -> trailing signal resets wd_seq to 0).
        let single_plan = DagCompactPlan {
            cfg: G2cfMmeCtrlV1::default(),
            table_span: dummy_span,
            table_bytes: vec![],
            total_mme_wds: 64,
            compact_wds: 64,
            passthrough_wds: 0,
            resets_wd_seq: true,
            passthrough_zero_spans: vec![],
            trains: 1,
            fused_trains: 0,
        };
        let after_single = before.map(|mut c| {
            c.patched_count = 35;
            c.skipped_count = 29;
            c.wd_seq = 0;
            c
        });
        assert_eq!(
            check_dag_counters(before, after_single, Some(&single_plan), 0).unwrap(),
            (35, 29, 0)
        );
        // Divergent core 1 fails closed.
        let mut div = after_single;
        div[1].patched_count = 34;
        div[1].skipped_count = 30;
        assert!(check_dag_counters(before, div, Some(&single_plan), 0).is_err());

        // 2. Multi-dispatch Compact + passthrough DAG (resets_wd_seq = false).
        let multi_plan = DagCompactPlan {
            total_mme_wds: 129,
            compact_wds: 128,
            passthrough_wds: 1,
            resets_wd_seq: false,
            ..single_plan
        };
        let after_multi = before.map(|mut c| {
            c.patched_count = 70;
            c.skipped_count = 58;
            c.passthrough_count = 1;
            c.wd_seq = 129;
            c
        });
        assert_eq!(
            check_dag_counters(before, after_multi, Some(&multi_plan), 1).unwrap(),
            (70, 58, 1)
        );
        let mut bad_seq = after_multi;
        bad_seq[0].wd_seq = 128;
        assert!(check_dag_counters(before, bad_seq, Some(&multi_plan), 1).is_err());

        // 3. Stock DAG on a Compact-capable session (mode 0 passthrough only).
        let after_stock = before.map(|mut c| {
            c.passthrough_count = 3;
            c.wd_seq = 3;
            c
        });
        assert_eq!(
            check_dag_counters(before, after_stock, None, 3).unwrap(),
            (0, 0, 3)
        );
        let mut bad_patch = after_stock;
        bad_patch[0].patched_count = 1;
        assert!(check_dag_counters(before, bad_patch, None, 3).is_err());
    }

    pub(super) fn memfd_pair(caps: u32) -> (std::fs::File, Pair) {
        use g2cf_proto::arc_engine::ENGINE_ARC_DCCM_SIZE;
        use g2cf_proto::mme_indirect::G2CF_MME_CTRL_DCCM_OFF;
        use std::ffi::c_int;
        use std::fs::File;
        use std::os::fd::{AsRawFd, FromRawFd};
        use std::os::unix::fs::FileExt;

        unsafe extern "C" {
            fn memfd_create(name: *const std::ffi::c_char, flags: u32) -> c_int;
        }
        // SAFETY: anonymous backing file for offline unit test only.
        let fd = unsafe { memfd_create(c"g2cf-mme-pair-test".as_ptr(), 1) };
        assert!(fd >= 0);
        // SAFETY: sole owner of `fd`.
        let file = unsafe { File::from_raw_fd(fd) };
        let stride = u64::from(ENGINE_ARC_DCCM_SIZE);
        let base = 4096u64;
        file.set_len(base + 2 * stride).unwrap();
        let boot = cores(caps);
        for (i, c) in boot.iter().enumerate() {
            file.write_all_at(
                &c.to_le_bytes(),
                base + i as u64 * stride + u64::from(G2CF_MME_CTRL_DCCM_OFF),
            )
            .unwrap();
        }
        let arcs = [
            Mme::from_test_fd(file.as_raw_fd(), base).unwrap(),
            Mme::from_test_fd(file.as_raw_fd(), base + stride).unwrap(),
        ];
        let pair = Pair {
            reader: None,
            parallel_window: false,
            parallel_setup: false,
            reporter: None,
            profiles: Default::default(),
            arcs: arcs.map(|arc| Arc::new(Mutex::new(arc))),
            layout: MmeLayout::Compact,
            v1_only: false,
            boot,
            config: G2cfMmeCtrlV1::default(),
        };
        (file, pair)
    }

    #[test]
    fn parallel_setup_coexists_with_reports_and_falls_back_on_single_cpu() {
        use g2cf_proto::mme_indirect::report;
        let (_file, mut pair) = memfd_pair(CAP_ALL | report::CAP_REPORTS);
        let area = crate::arena::Arena::hbm(0x1001_6000_5000_1780, reports::GUARDED as u64)
            .unwrap()
            .backing();
        pair.install_test_reporter(area);

        // Single-CPU admission refuses both parallel modes without mutating state.
        assert!(pair.sync_reader(false, true, Some(1)).is_err());
        assert!(!pair.parallel_setup && !pair.parallel_window && pair.reader.is_none());
        assert!(pair.sync_reader(true, false, Some(1)).is_err());
        assert!(!pair.parallel_setup && !pair.parallel_window && pair.reader.is_none());
        // Serial read_setup still works on single CPU.
        let serial = pair.read_setup().unwrap();
        assert_eq!(serial, pair.boot);

        // Enable parallel setup with simulated 2 CPUs: reports remain admissible!
        pair.sync_reader(false, true, Some(2)).unwrap();
        assert!(pair.parallel_setup && !pair.parallel_window && pair.reader.is_some());
        pair.can_enable_reports().unwrap();
        pair.set_test_reports_enabled(true);
        assert!(pair.reports_enabled());
        // Parallel window readback is STILL mutually exclusive with G2R1 reports.
        assert!(pair.set_parallel_readback(true).is_err());
        assert!(pair.parallel_setup && !pair.parallel_window && pair.reader.is_some());

        // Disabling G2R1 allows enabling parallel window readback alongside setup.
        pair.set_test_reports_enabled(false);
        pair.sync_reader(true, true, Some(2)).unwrap();
        assert!(pair.parallel_window && pair.parallel_setup && pair.reader.is_some());
        // Parallel window blocks G2R1 even when setup is also enabled.
        assert!(pair.can_enable_reports().is_err());
        // Disabling parallel window keeps the helper alive for setup and unblocks G2R1.
        pair.set_parallel_readback(false).unwrap();
        assert!(!pair.parallel_window && pair.parallel_setup && pair.reader.is_some());
        pair.can_enable_reports().unwrap();

        // Disabling parallel setup joins the helper immediately when window is off.
        pair.set_parallel_setup_readback(false).unwrap();
        assert!(!pair.parallel_window && !pair.parallel_setup && pair.reader.is_none());

        // Enabling reports first, then parallel setup also succeeds cleanly.
        pair.set_test_reports_enabled(true);
        pair.sync_reader(false, true, Some(2)).unwrap();
        assert!(pair.parallel_setup && pair.reports_enabled() && pair.reader.is_some());
        // Single-CPU refusal when enabling window while setup is active does not drop setup.
        pair.set_test_reports_enabled(false);
        pair.disable_parallel();
        assert!(!pair.parallel_setup && !pair.parallel_window && pair.reader.is_none());
    }

    #[test]
    fn sram_b_image_caps_support_reports_and_profiles_parity() {
        use g2cf_proto::arc_engine::ENGINE_ARC_DCCM_SIZE;
        use g2cf_proto::mme_indirect::{profile, report};
        use std::os::unix::fs::FileExt;

        let area = crate::arena::Arena::hbm(0x1001_6000_5000_1780, reports::GUARDED as u64)
            .unwrap()
            .backing();
        let stride = u64::from(ENGINE_ARC_DCCM_SIZE);
        let base = 4096u64;
        for caps in [SRAM_B_CAPS, SRAM_B_CAPS | LATER_CAPS] {
            assert_eq!(caps & !LATER_CAPS, SRAM_B_CAPS);
            let (file, mut pair) = memfd_pair(caps);
            assert_eq!(pair.kind(), SRAM_B_CAPS);
            assert_eq!(pair.capabilities(), caps);
            // Initialize fresh G2R1 (with boot HBM1 window) and G2P1 ports on both cores.
            let mut r_init = [0u8; report::PORT_BYTES];
            r_init[0..4].copy_from_slice(&report::MAGIC.to_le_bytes());
            r_init[4..8].copy_from_slice(&report::ABI.to_le_bytes());
            r_init[32..36].copy_from_slice(&G2CF_HBM_VA_PREFIX_VAL.to_le_bytes());
            r_init[36..40].copy_from_slice(&5u32.to_le_bytes());
            let p_init = profile::PortV1 {
                magic: profile::MAGIC,
                abi_version: profile::ABI,
                ..Default::default()
            };
            for i in 0..2 {
                file.write_all_at(
                    &r_init,
                    base + i as u64 * stride + u64::from(report::DCCM_OFF),
                )
                .unwrap();
                file.write_all_at(
                    &p_init.to_le_bytes(),
                    base + i as u64 * stride + u64::from(profile::DCCM_OFF),
                )
                .unwrap();
            }
            // Before probe_reports, enabling reports is refused.
            assert!(pair.can_enable_reports().is_err());
            assert_eq!(pair.reports_left(), None);
            // probe_reports admits both G2R1 reports and G2P1 profiles on SRAM-B caps.
            pair.probe_reports(area).unwrap();
            pair.can_enable_reports().unwrap();
            assert!(pair.reports_left().is_some());
            assert!(!pair.reports_enabled());
            pair.set_test_reports_enabled(true);
            assert!(pair.reports_enabled());
            assert!(pair.set_parallel_readback(true).is_err());
            pair.set_test_reports_enabled(false);
        }
    }

    #[test]
    fn parallel_setup_readback_and_apply_validate_both_cores() {
        use g2cf_proto::arc_engine::ENGINE_ARC_DCCM_SIZE;
        use g2cf_proto::mme_indirect::G2CF_MME_CTRL_DCCM_OFF;
        use std::os::unix::fs::FileExt;

        let (file, mut pair) = memfd_pair(CAP_ALL);
        let base = 4096u64;
        let stride = u64::from(ENGINE_ARC_DCCM_SIZE);
        let ack_off = u64::from(G2CF_MME_CTRL_DCCM_OFF) + 0x48;
        let fault_off = u64::from(G2CF_MME_CTRL_DCCM_OFF) + 0x1c;
        let wd_off = u64::from(G2CF_MME_CTRL_DCCM_OFF) + 0x50;

        pair.sync_reader(false, true, Some(2)).unwrap();
        // Update wd_seq on both cores and verify parallel read_setup sees exact values.
        for i in 0..2u64 {
            file.write_all_at(&1402u32.to_le_bytes(), base + i * stride + wd_off)
                .unwrap();
        }
        let got = pair.read_setup().unwrap();
        assert_eq!([got[0].wd_seq, got[1].wd_seq], [1402, 1402]);

        // Tampering a diagnostic field on EITHER core fails closed in parallel read_setup.
        for core in 0..2u64 {
            file.write_all_at(&1u32.to_le_bytes(), base + core * stride + fault_off)
                .unwrap();
            assert!(pair.read_setup().is_err());
            file.write_all_at(&0u32.to_le_bytes(), base + core * stride + fault_off)
                .unwrap();
        }
        assert!(pair.read_setup().is_ok());

        // Exercise apply_setup + restore_passthrough_setup with simulated firmware acks.
        let responder_file = file.try_clone().unwrap();
        let cfg_off = u64::from(G2CF_MME_CTRL_DCCM_OFF) + 0x20;
        let handle = std::thread::spawn(move || {
            for want in [1u32, 2u32] {
                for i in 0..2u64 {
                    let mut buf = [0u8; 4];
                    loop {
                        responder_file
                            .read_exact_at(&mut buf, base + i * stride + cfg_off)
                            .unwrap();
                        if u32::from_le_bytes(buf) == want {
                            responder_file
                                .write_all_at(&want.to_le_bytes(), base + i * stride + ack_off)
                                .unwrap();
                            break;
                        }
                        std::thread::yield_now();
                    }
                }
            }
        });
        let applied = pair
            .apply_setup(G2cfMmeCtrlV1 {
                mode: MODE_PASSTHROUGH,
                flags: CTRL_FLAG_RESET_ON_DISPATCH_ECB,
                ..Default::default()
            })
            .unwrap();
        assert_eq!([applied[0].ack_seq, applied[1].ack_seq], [1, 1]);
        assert_eq!([applied[0].wd_seq, applied[1].wd_seq], [1402, 1402]);
        let restored = pair.restore_passthrough_setup().unwrap();
        assert_eq!([restored[0].ack_seq, restored[1].ack_seq], [2, 2]);
        assert_eq!([restored[0].flags, restored[1].flags], [0, 0]);
        handle.join().unwrap();

        // Verify same_active_config compares wd_seq_start while ignoring cfg_seq.
        pair.config.wd_seq_start = 40;
        let mut same = pair.config;
        same.cfg_seq = pair.config.cfg_seq.wrapping_add(1);
        assert!(pair.same_active_config(same));
        let mut diff_zero = same;
        diff_zero.wd_seq_start = 0;
        assert!(!pair.same_active_config(diff_zero));
        let mut diff_other = same;
        diff_other.wd_seq_start = 41;
        assert!(!pair.same_active_config(diff_other));

        pair.disable_parallel();
    }

    #[test]
    fn uncompacted_entry_keeps_the_table_or_restores_passthrough() {
        use g2cf_proto::{arc_engine::ENGINE_ARC_DCCM_SIZE, mme_indirect::G2CF_MME_CTRL_DCCM_OFF};
        use std::os::unix::fs::FileExt;
        let at = |i: usize| {
            4096 + i as u64 * u64::from(ENGINE_ARC_DCCM_SIZE) + u64::from(G2CF_MME_CTRL_DCCM_OFF)
        };
        let (file, mut pair) = memfd_pair(CAP_ALL);
        let write = |c: Cores| {
            for (i, c) in c.iter().enumerate() {
                file.write_all_at(&c.to_le_bytes(), at(i)).unwrap();
            }
        };
        // An active Compact table as both cores report it after some work.
        let table = 0x0100_0000;
        pair.config = G2cfMmeCtrlV1 {
            cfg_seq: 1,
            mode: MODE_BUCKET_V2,
            flags: CTRL_FLAG_COMPACT_BUCKETS,
            table_entries: 1,
            table_hbm_addr_lo: table,
            table_hbm_addr_hi: G2CF_HBM_VA_PREFIX_VAL,
            router_hbm_off: 0x0300_0000,
            router_entries: 4,
            ..Default::default()
        };
        let cfg = pair.config;
        let live = pair.boot.map(|c| G2cfMmeCtrlV1 {
            magic: c.magic,
            abi_version: c.abi_version,
            caps: c.caps,
            state: c.state,
            arc_num: c.arc_num,
            engine_index: c.engine_index,
            ack_seq: 1,
            win_msb: G2CF_HBM_VA_PREFIX_VAL,
            win_lsb: table >> 28,
            wd_seq: 8,
            patched_count: 5,
            skipped_count: 3,
            ..cfg
        });
        write(live);

        // Keeping never writes a request. A fresh read verifies both cores.
        assert_eq!(pair.enter_uncompacted(None, true).unwrap(), (live, false));
        for i in 0..2 {
            let mut bad = live;
            bad[i].fault_code = 1;
            write(bad);
            assert!(pair.enter_uncompacted(None, true).is_err());
            // A carried snapshot was verified at the previous drain.
            let kept = pair.enter_uncompacted(Some(live), true).unwrap();
            assert_eq!(kept, (live, false));
        }
        write(live);
        assert_eq!(pair.config.to_le_bytes(), cfg.to_le_bytes());
        assert_eq!(pair.read().unwrap(), live);

        // A descriptor that reached either core moves at least one counter,
        // also when the table resets the cursor at every dispatch.
        assert_eq!(check_dag_counters(live, live, None, 0).unwrap(), (0, 0, 0));
        for cores in [&[0][..], &[1], &[0, 1]] {
            for stray in [
                |c: &mut G2cfMmeCtrlV1| c.patched_count += 1,
                |c: &mut G2cfMmeCtrlV1| c.skipped_count += 1,
                |c: &mut G2cfMmeCtrlV1| c.passthrough_count += 1,
                |c: &mut G2cfMmeCtrlV1| c.wd_seq += 1,
                |c: &mut G2cfMmeCtrlV1| c.wd_seq = 0,
            ] {
                let mut after = live;
                cores.iter().for_each(|&i| stray(&mut after[i]));
                assert!(check_dag_counters(live, after, None, 0).is_err());
            }
        }

        // Stock descriptors need passthrough, whatever snapshot is carried.
        let boot = pair.boot;
        let stock = |seq| {
            boot.map(|mut c| {
                (c.cfg_seq, c.ack_seq) = (seq, seq);
                (c.wd_seq, c.patched_count, c.skipped_count) = (8, 5, 3);
                c
            })
        };
        for (seq, prior) in [(2, Some(live)), (3, None)] {
            let want = stock(seq);
            pair.config = G2cfMmeCtrlV1 {
                cfg_seq: seq - 1,
                ..cfg
            };
            write(live);
            let got = std::thread::scope(|scope| {
                scope.spawn(|| {
                    let start = Instant::now();
                    for (i, c) in want.iter().enumerate() {
                        let mut word = [0; 4];
                        while u32::from_le_bytes(word) != seq {
                            assert!(start.elapsed() < Duration::from_secs(3));
                            file.read_exact_at(&mut word, at(i) + 0x20).unwrap();
                        }
                        file.write_all_at(&c.to_le_bytes(), at(i)).unwrap();
                    }
                });
                pair.enter_uncompacted(prior, false)
            });
            assert_eq!(got.unwrap(), (want, true));
        }
        // Passthrough is already active: no request either way.
        for keep in [false, true] {
            let got = pair.enter_uncompacted(None, keep).unwrap();
            assert_eq!(got, (stock(3), false));
        }
        assert_eq!(pair.config.cfg_seq, 3);
    }
}
