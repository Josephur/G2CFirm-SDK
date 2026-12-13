// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::packets::dag::DagCompactPlan;
use crate::runtime::control::Mme;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;
mod reader;
pub(in crate::runtime) mod reports;
use reader::Reader;

type Cores = [G2cfMmeCtrlV1; 2];

fn window(c: &G2cfMmeCtrlV1) -> [u32; 3] {
    [c.win_msb, c.win_lsb, c.win_ofs]
}

fn check_pair(layout: MmeLayout, cores: Cores, cfg: G2cfMmeCtrlV1, boot: Cores) -> Result<()> {
    let check = match layout {
        MmeLayout::Original => validate_v2_pair,
        MmeLayout::Compact => validate_compact_pair,
    };
    check(&cores).map_err(|e| format!("MME negotiation fault {e}: {cores:#x?}"))?;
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
    let mut totals = [(0u32, 0u32, 0u32); 2];
    for (i, (a, b)) in before.iter().zip(after).enumerate() {
        let patched = b.patched_count.wrapping_sub(a.patched_count);
        let skipped = b.skipped_count.wrapping_sub(a.skipped_count);
        let passthrough = b.passthrough_count.wrapping_sub(a.passthrough_count);
        match compact {
            Some((reset, routed, bypass)) => {
                let expected_wd_seq = if reset {
                    // Trailing static-only Group::Mme signal page dispatches a
                    // 0-WD ECB that resets wd_seq back to 0 when
                    // CTRL_FLAG_RESET_ON_DISPATCH_ECB is set.
                    0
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
    reporter: Option<reports::Reporter>,
    arcs: [Arc<Mutex<Mme>>; 2],
    layout: MmeLayout,
    boot: Cores,
    config: G2cfMmeCtrlV1,
}

impl Pair {
    pub fn open(dev: &Device, layout: MmeLayout) -> Result<Self> {
        let arcs = [Mme::open(dev, 0)?, Mme::open(dev, 1)?];
        let boot = [arcs[0].snapshot()?, arcs[1].snapshot()?];
        let pair = Self {
            reader: None,
            reporter: None,
            arcs: arcs.map(|arc| Arc::new(Mutex::new(arc))),
            layout,
            boot,
            config: Default::default(),
        };
        check_pair(layout, boot, pair.config, boot)?;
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

    fn arc(&self, i: usize) -> Result<MutexGuard<'_, Mme>> {
        self.arcs[i]
            .lock()
            .map_err(|_| "MME mapping lock poisoned".into())
    }

    pub fn set_parallel_readback(&mut self, enabled: bool) -> Result<()> {
        if !enabled {
            self.reader = None;
        } else if self.reports_enabled() {
            return Err("disable MME completion reports first".into());
        } else if self.reader.is_none() {
            self.reader = Some(Reader::start(self.arcs[1].clone())?);
        }
        Ok(())
    }

    pub fn read(&self) -> Result<Cores> {
        let cores = [self.arc(0)?.snapshot()?, self.arc(1)?.snapshot()?];
        check_pair(self.layout, cores, self.config, self.boot)?;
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
        let bytes = if let Some(reader) = &mut self.reader {
            reader.both(|| {
                Ok(self.arcs[0]
                    .lock()
                    .map_err(|_| "MME mapping lock poisoned")?
                    .snapshot_bytes())
            })?
        } else {
            [self.arc(0)?.snapshot_bytes(), self.arc(1)?.snapshot_bytes()]
        };
        if let Some(start) = start {
            *elapsed += start.elapsed();
        }
        let cores = [
            G2cfMmeCtrlV1::from_le_bytes(&bytes[0]).map_err(|e| e.to_string())?,
            G2cfMmeCtrlV1::from_le_bytes(&bytes[1]).map_err(|e| e.to_string())?,
        ];
        check_pair(self.layout, cores, self.config, self.boot)?;
        Ok(cores)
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
    pub fn apply(&mut self, mut cfg: G2cfMmeCtrlV1) -> Result<Cores> {
        cfg.cfg_seq = self
            .config
            .cfg_seq
            .checked_add(1)
            .ok_or("MME generation exhausted")?;
        validate_ctrl_config(&cfg).map_err(fault)?;
        self.config = cfg;
        for i in 0..2 {
            self.arc(i)?.publish(cfg);
        }
        let start = Instant::now();
        for i in 0..2 {
            let arc = self.arc(i)?;
            while arc.ack_seq() != cfg.cfg_seq {
                if start.elapsed() > Duration::from_secs(2) {
                    return Err(format!("MME acknowledgement timeout {:?}", arc.snapshot()?).into());
                }
            }
        }
        self.read()
    }

    /// Restore both MME ARCs to `MODE_PASSTHROUGH` (`mode == 0`, `flags == 0`)
    /// and verify original `ARC_REGION6_HBM2` windows and zero faults.
    pub fn restore_passthrough(&mut self) -> Result<Cores> {
        self.apply(G2cfMmeCtrlV1::default())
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
mod tests {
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
}
