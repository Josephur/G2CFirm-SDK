// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::runtime::control::Mme;
use std::time::Instant;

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

pub(super) struct Pair {
    arcs: [Mme; 2],
    layout: MmeLayout,
    boot: Cores,
    config: G2cfMmeCtrlV1,
}

impl Pair {
    pub fn open(dev: &Device, layout: MmeLayout) -> Result<Self> {
        let arcs = [Mme::open(dev, 0)?, Mme::open(dev, 1)?];
        let boot = [arcs[0].snapshot()?, arcs[1].snapshot()?];
        let pair = Self {
            arcs,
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

    pub fn read(&self) -> Result<Cores> {
        let cores = [self.arcs[0].snapshot()?, self.arcs[1].snapshot()?];
        check_pair(self.layout, cores, self.config, self.boot)?;
        Ok(cores)
    }

    // Called only on a drained stream. Restoration must still publish after
    // a refusal or a partial acknowledgement, even with a latched fault.
    fn apply(&mut self, mut cfg: G2cfMmeCtrlV1) -> Result<Cores> {
        cfg.cfg_seq = self
            .config
            .cfg_seq
            .checked_add(1)
            .ok_or("MME generation exhausted")?;
        validate_ctrl_config(&cfg).map_err(fault)?;
        self.config = cfg;
        for arc in &self.arcs {
            arc.publish(cfg);
        }
        let start = Instant::now();
        for arc in &self.arcs {
            while arc.snapshot()?.ack_seq != cfg.cfg_seq {
                if start.elapsed() > Duration::from_secs(2) {
                    return Err(format!("MME acknowledgement timeout {:?}", arc.snapshot()?).into());
                }
            }
        }
        self.read()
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
}
