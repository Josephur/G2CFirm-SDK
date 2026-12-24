// SPDX-License-Identifier: MIT OR Apache-2.0
//! Retained Compact tables. Only the exclusive owner may change a selector,
//! after a checked drain. The shadow advances after BOTH ARCs agree.
use super::*;
use g2cf_proto::mme_indirect::profile::{self, PortV1, ProfileSlot, ProfileTable};
use std::sync::atomic::{Ordering, fence};

type Key = (u64, u64);

#[derive(Default)]
pub(super) struct Profiles {
    table: ProfileTable,
    keys: [Option<Key>; profile::SLOTS],
    last_cmd: u32,
    admitted: bool,
    fast_select: bool,
}

struct Install {
    key: Key,
    desc: ProfileSlot,
    cmd: u32,
    next: ProfileTable,
}

pub(in crate::runtime) struct Installation(Vec<Install>);

impl Profiles {
    pub(super) fn on_passthrough(&mut self) {
        self.table.on_g2m1_passthrough();
    }

    fn slot(&self, key: Key) -> Option<u8> {
        self.keys
            .iter()
            .position(|k| *k == Some(key))
            .map(|i| i as u8)
    }

    fn reserve(&self, count: usize) -> Result<()> {
        // Keep enough space to deselect and evict at any point, even when the
        // last graph is Compact. Eviction must never reset the wire sequence.
        let available = profile::MAX_SEQ
            .checked_sub(self.table.last_seq())
            .ok_or("invalid MME profile command sequence")?;
        if count.checked_add(2).is_none_or(|n| n > available as usize) {
            return Err("MME profile command sequence exhausted".into());
        }
        Ok(())
    }

    fn plan(&self, entries: &[(Key, &DagCompactPlan)], caps: u32) -> Result<Installation> {
        if !self.admitted
            || self.table.installed_mask() != 0
            || !(1..=profile::SLOTS).contains(&entries.len())
        {
            return Err("need a fresh G2P1 profile set with 1..=16 Compact programs".into());
        }
        self.reserve(entries.len() + 1)?;
        let mut pending = Vec::with_capacity(entries.len());
        let mut next = self.table.clone();
        for (i, &(key, plan)) in entries.iter().enumerate() {
            let c = &plan.cfg;
            let table = (u64::from(c.table_hbm_addr_hi) << 32) | u64::from(c.table_hbm_addr_lo);
            let desc = ProfileSlot::from_compact_ctrl(c, next.used_runs()).map_err(fault)?;
            if entries[..i].iter().any(|e| e.0 == key)
                || plan.table_span.address() != table
                || c.router_entries != plan.total_mme_wds
                || c.wd_seq_start != 0
                || (c.flags & CTRL_FLAG_RESET_ON_DISPATCH_ECB != 0) != plan.resets_wd_seq
                || c.flags & CTRL_FLAG_RESET_ON_ALLOC_BARRIER != 0
                || plan.table_bytes.len() != usize::from(desc.run_count) * COMPACT_RUN_BYTES
            {
                return Err("duplicate profile or inconsistent sealed Compact plan".into());
            }
            let runs = plan
                .table_bytes
                .chunks_exact(COMPACT_RUN_BYTES)
                .map(G2cfMmeCompactRun::from_le_bytes)
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?;
            let slot = i as u8;
            let cmd = next
                .prepare_install_with_caps(slot, &desc, &runs, caps)
                .map_err(fault)?;
            next.commit_install(slot, desc, cmd & profile::SEQ_MASK)
                .map_err(fault)?;
            pending.push(Install {
                key,
                desc,
                cmd,
                next: next.clone(),
            });
        }
        Ok(Installation(pending))
    }
}

fn request(cmd: u32, wd_seq: u32, install: Option<ProfileSlot>) -> Result<PortV1> {
    let mut req = PortV1 {
        cmd,
        expected_wd_seq: wd_seq,
        ..Default::default()
    };
    if let Some(d) = install {
        req.flags = d.flags;
        req.table_hbm_addr_lo = d.table_hbm_addr_lo;
        req.table_hbm_addr_hi = d.table_hbm_addr_hi;
        req.run_range = d.run_range().map_err(fault)?;
        req.router_hbm_off = d.router_hbm_off;
        req.router_entries = d.router_entries;
        req.sync_sob_lbu_addr = d.sync_sob_lbu_addr;
    }
    Ok(req)
}

fn derive_profile_snapshot(
    layout: MmeLayout,
    cur: Cores,
    cfg: G2cfMmeCtrlV1,
    boot: Cores,
) -> Result<Cores> {
    let win = validate_ctrl_config(&cfg).map_err(fault)?;
    let mut derived = cur;
    for (c, initial) in derived.iter_mut().zip(boot) {
        c.mode = cfg.mode;
        c.flags = cfg.flags;
        c.table_hbm_addr_lo = cfg.table_hbm_addr_lo;
        c.table_hbm_addr_hi = cfg.table_hbm_addr_hi;
        c.table_entries = cfg.table_entries;
        c.router_hbm_off = cfg.router_hbm_off;
        c.router_entries = cfg.router_entries;
        c.wd_seq_start = cfg.wd_seq_start;
        c.wd_seq_end = cfg.wd_seq_end;
        c.sync_sob_lbu_addr = cfg.sync_sob_lbu_addr;
        let [msb, lsb, ofs] = win
            .as_ref()
            .map_or(window(&initial), |w| [w.win_msb, w.win_lsb, w.win_ofs]);
        c.win_msb = msb;
        c.win_lsb = lsb;
        c.win_ofs = ofs;
    }
    check_pair(layout, derived, cfg, boot)?;
    check_activation(cur, derived, false)?;
    Ok(derived)
}

impl Pair {
    pub(in crate::runtime) fn set_fast_profile_select(&mut self, enabled: bool) {
        self.profiles.fast_select = enabled;
    }
    pub(super) fn probe_profiles(&mut self) -> Result<()> {
        if self.boot[0].caps & profile::CAP_PROFILES == 0 {
            return Ok(());
        }
        profile::validate_profile_pair(&self.boot).map_err(fault)?;
        if !matches!(self.kind(), PROFILE_CAPS | SRAM_B_CAPS) {
            return Err("unsupported G2P1 capability mask".into());
        }
        for i in 0..2 {
            let port = self.arc(i)?.profile_port();
            port.validate_fresh_idle().map_err(fault)?;
            if port.to_words()[6..].iter().any(|&w| w != 0) {
                return Err("MME profile port was not zeroed at boot".into());
            }
        }
        self.profiles.admitted = true;
        Ok(())
    }

    pub(in crate::runtime) fn supports_profiles(&self) -> bool {
        self.profiles.admitted
    }

    pub(in crate::runtime) fn has_profiles(&self) -> bool {
        self.profiles.table.installed_mask() != 0
    }

    pub(in crate::runtime) fn registered(&self, key: Key) -> bool {
        self.profiles.slot(key).is_some()
    }

    pub(in crate::runtime) fn check_profile_capacity(&self, count: usize) -> Result<()> {
        self.profiles.reserve(count)
    }

    pub(in crate::runtime) fn plan_profiles(
        &self,
        entries: &[(Key, &DagCompactPlan)],
    ) -> Result<Installation> {
        self.profiles.plan(entries, self.capabilities())
    }

    fn send_profile(
        &mut self,
        cmd: u32,
        install: Option<ProfileSlot>,
        cur: Cores,
        cfg: G2cfMmeCtrlV1,
        next: ProfileTable,
        allow_fast: bool,
    ) -> Result<Cores> {
        self.check_owed()?;
        if !self.profiles.admitted
            || cur[0].wd_seq != cur[1].wd_seq
            || cfg.cfg_seq != self.config.cfg_seq
        {
            return Err("MME profile capability, cursor or generation mismatch".into());
        }
        check_pair(self.layout, cur, self.config, self.boot)?;
        validate_ctrl_config(&cfg).map_err(fault)?;
        let req = request(cmd, cur[0].wd_seq, install)?;
        let cold = install.is_some() || next.installed_mask() == 0;
        let op = (cmd >> profile::OP_SHIFT) & profile::OP_MASK;
        let fast = allow_fast
            && self.profiles.fast_select
            && !cold
            && matches!(op, profile::OP_SELECT | profile::OP_DESELECT);
        {
            // Lock both mappings before the first posted write. No setup
            // reader is in flight, and no work can enter between the writes.
            let arcs = [self.arc(0)?, self.arc(1)?];
            if cold {
                for arc in &arcs {
                    arc.profile_port()
                        .validate_idle(self.profiles.last_cmd, self.profiles.table.state_info())
                        .map_err(fault)?;
                }
            }
            for arc in &arcs {
                arc.request_profile(&req, install.is_some());
            }
            let start = Instant::now();
            let mut ack = [self.profiles.last_cmd; 2];
            // Read once more after the limit, as the host may have paused.
            let mut last = false;
            while ack.contains(&self.profiles.last_cmd) {
                if last {
                    return Err(format!(
                        "MME profile acknowledgement timeout cmd={cmd:#x} ack={ack:x?}"
                    )
                    .into());
                }
                last = start.elapsed() > Duration::from_secs(2);
                for (a, arc) in ack.iter_mut().zip(&arcs) {
                    if *a == self.profiles.last_cmd {
                        *a = arc.profile_ack();
                    }
                }
            }
            fence(Ordering::SeqCst);
            for (i, arc) in arcs.iter().enumerate() {
                let status = arc.profile_status();
                if ack[i] != cmd || status != [0, next.state_info_word()] {
                    return Err(format!("MME profile rejected on engine {i} cmd={cmd:#x} ack={ack:x?} status={status:x?}").into());
                }
                if cold {
                    let live = arc.profile_port();
                    live.validate_idle(cmd, next.state_info()).map_err(fault)?;
                    if live.expected_wd_seq != req.expected_wd_seq
                        || (install.is_some() && live.to_words()[7..14] != req.to_words()[7..14])
                    {
                        return Err(
                            "MME profile request changed during installation or eviction".into(),
                        );
                    }
                }
            }
        }
        let observed = if fast {
            let derived = derive_profile_snapshot(self.layout, cur, cfg, self.boot)?;
            self.config = cfg;
            derived
        } else {
            self.config = cfg;
            let live = self.read_setup()?;
            check_activation(cur, live, false)?;
            live
        };
        self.profiles.table = next;
        self.profiles.last_cmd = cmd;
        Ok(observed)
    }

    pub(in crate::runtime) fn install_profiles(
        &mut self,
        installation: Installation,
    ) -> Result<()> {
        let mut cur = self.read_setup()?;
        if self.config.mode != MODE_PASSTHROUGH || self.config.flags != 0 {
            let restored = self.restore_passthrough()?;
            check_activation(cur, restored, false)?;
            cur = restored;
        }
        for (slot, install) in installation.0.into_iter().enumerate() {
            cur = self.send_profile(
                install.cmd,
                Some(install.desc),
                cur,
                self.config,
                install.next,
                false,
            )?;
            self.profiles.keys[slot] = Some(install.key);
        }
        Ok(())
    }

    pub(in crate::runtime) fn select_profile(&mut self, key: Key, cur: Cores) -> Result<Cores> {
        let slot = self.profiles.slot(key).ok_or("unregistered MME profile")?;
        let mut next = self.profiles.table.clone();
        let (cmd, start) = next.prepare_select(slot, cur[0].wd_seq).map_err(fault)?;
        let cfg = next
            .slot(slot)
            .ok_or("missing MME profile")?
            .to_ctrl_v1(self.config.cfg_seq, start);
        next.commit_select(slot, cmd & profile::SEQ_MASK)
            .map_err(fault)?;
        self.send_profile(cmd, None, cur, cfg, next, true)
    }

    pub(in crate::runtime) fn profile_active(&self, key: Key) -> bool {
        self.profiles
            .table
            .active_slot()
            .is_some_and(|i| self.profiles.keys[usize::from(i)] == Some(key))
    }

    fn deselect_profile_inner(&mut self, cur: Cores, allow_fast: bool) -> Result<Cores> {
        let mut next = self.profiles.table.clone();
        let cmd = next.prepare_deselect().map_err(fault)?;
        next.commit_deselect(cmd & profile::SEQ_MASK)
            .map_err(fault)?;
        let cfg = G2cfMmeCtrlV1 {
            cfg_seq: self.config.cfg_seq,
            ..Default::default()
        };
        self.send_profile(cmd, None, cur, cfg, next, allow_fast)
    }

    pub(in crate::runtime) fn deselect_profile(&mut self, cur: Cores) -> Result<Cores> {
        self.deselect_profile_inner(cur, true)
    }

    pub(in crate::runtime) fn evict_profiles(&mut self) -> Result<()> {
        if !self.has_profiles() {
            return Ok(());
        }
        let mut cur = self.read()?;
        if self.profiles.table.active_slot().is_some() {
            // Eviction always performs full control-block readback.
            cur = self.deselect_profile_inner(cur, false)?;
        }
        let mut next = self.profiles.table.clone();
        let cmd = next.prepare_evict_all().map_err(fault)?;
        next.commit_evict_all(cmd & profile::SEQ_MASK)
            .map_err(fault)?;
        self.send_profile(cmd, None, cur, self.config, next, false)?;
        self.profiles.keys.fill(None);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::memfd_pair;
    use super::*;
    use g2cf_proto::arc_engine::ENGINE_ARC_DCCM_SIZE;
    use std::fs::File;
    use std::os::unix::fs::FileExt;

    const CAPS: u32 = CAP_ALL | report::CAP_REPORTS | profile::CAP_PROFILES;

    fn addr(i: usize, off: u32) -> u64 {
        4096 + i as u64 * u64::from(ENGINE_ARC_DCCM_SIZE) + u64::from(off)
    }

    fn port(i: usize) -> u64 {
        addr(i, profile::DCCM_OFF)
    }

    fn fresh_pair() -> (File, Pair) {
        let (f, mut p) = memfd_pair(CAPS);
        let init = PortV1 {
            magic: profile::MAGIC,
            abi_version: profile::ABI,
            ..Default::default()
        };
        for i in 0..2 {
            f.write_all_at(&init.to_le_bytes(), port(i)).unwrap();
        }
        p.probe_profiles().unwrap();
        (f, p)
    }

    fn plan(runs: u32, base: u32) -> DagCompactPlan {
        let cfg = G2cfMmeCtrlV1 {
            mode: MODE_BUCKET_V2,
            flags: CTRL_FLAG_COMPACT_BUCKETS | CTRL_FLAG_WAIT_VIRT_TPC_SOB,
            table_entries: runs,
            table_hbm_addr_lo: base,
            table_hbm_addr_hi: G2CF_HBM_VA_PREFIX_VAL,
            router_hbm_off: 0x0300_0000,
            router_entries: runs + 3,
            ..Default::default()
        };
        let table_bytes = (1..=runs)
            .flat_map(|end| {
                G2cfMmeCompactRun {
                    b: [0x1001_6000_1000_0000, 0x1001_6000_2000_0000],
                    end: if end == runs { runs + 3 } else { end },
                    count: 4,
                    stride_bytes: 0x8000,
                    k: 64,
                    n: 128,
                    max_rows: 8,
                    flags: 0,
                    fp8_bias: 0,
                    reserved: [0; 4],
                }
                .to_le_bytes()
            })
            .collect::<Vec<_>>();
        let table_span = crate::arena::Arena::hbm(
            u64::from(cfg.table_hbm_addr_hi) << 32 | u64::from(base),
            table_bytes.len() as u64,
        )
        .unwrap()
        .backing();
        DagCompactPlan {
            cfg,
            table_bytes,
            table_span,
            total_mme_wds: runs + 3,
            compact_wds: runs + 3,
            passthrough_wds: 0,
            resets_wd_seq: false,
            passthrough_zero_spans: vec![],
            trains: 1,
            fused_trains: 0,
        }
    }

    #[test]
    fn refuse_invalid_profile_sets_before_either_doorbell() {
        let a = plan(257, 0x0100_0000);
        let b = plan(255, 0x0200_0000);
        let entries = [((1, 1), &a), ((1, 2), &b)];
        let (_f, old) = memfd_pair(CAP_ALL | report::CAP_REPORTS);
        assert!(old.plan_profiles(&entries).is_err());
        let (f, p) = fresh_pair();
        assert!(p.plan_profiles(&entries).is_ok());
        assert!(p.plan_profiles(&[]).is_err());
        assert!(p.plan_profiles(&[entries[1]; 17]).is_err());
        assert!(p.plan_profiles(&[entries[1]; 2]).is_err());
        assert!(
            p.plan_profiles(&[entries[0], ((1, 2), &plan(256, 0x0200_0000))])
                .is_err()
        );
        let mut corrupt = plan(1, 0x0200_0000);
        corrupt.table_bytes[63] = 1;
        assert!(p.plan_profiles(&[entries[0], ((1, 2), &corrupt)]).is_err());
        corrupt.table_bytes[63] = 0;
        corrupt.cfg.flags |= CTRL_FLAG_RESET_ON_ALLOC_BARRIER;
        assert!(p.plan_profiles(&[((1, 2), &corrupt)]).is_err());
        assert!(
            p.check_profile_capacity(profile::MAX_SEQ as usize - 2)
                .is_ok()
        );
        assert!(
            p.check_profile_capacity(profile::MAX_SEQ as usize - 1)
                .is_err()
        );
        assert!(p.check_profile_capacity(usize::MAX).is_err());
        for i in 0..2 {
            assert_eq!(p.arc(i).unwrap().profile_port().cmd, 0);
        }
        drop(p);
        drop(f);
    }

    #[test]
    fn profile_handshake_requires_matching_fresh_layouts() {
        for i in 0..2 {
            for off in [0, 4, 8, 12, 16, 20, 24, 52, 56, 60] {
                let (f, mut p) = fresh_pair();
                f.write_all_at(&123u32.to_le_bytes(), port(i) + off)
                    .unwrap();
                assert!(p.probe_profiles().is_err());
            }
        }
    }

    fn read_word(f: &File, addr: u64) -> u32 {
        let mut bytes = [0; 4];
        f.read_exact_at(&mut bytes, addr).unwrap();
        u32::from_le_bytes(bytes)
    }

    // Simulate firmware acknowledgements on separate anonymous file pages.
    // The expected requests, masks and cursor origins are specified by the
    // test rather than read from the driver's shadow state.
    fn respond(
        f: &File,
        boot: Cores,
        cmd: u32,
        info: u32,
        active: Option<&DagCompactPlan>,
        bad: u32,
    ) {
        let start = Instant::now();
        for (i, mut c) in boot.into_iter().enumerate() {
            let at = port(i);
            while read_word(f, at + 8) != cmd {
                assert!(start.elapsed() < Duration::from_secs(3));
                std::thread::yield_now();
            }
            assert_eq!(read_word(f, at + 24), c.wd_seq);
            for off in [56, 60] {
                assert_eq!(read_word(f, at + off), 0);
            }
            if let Some(plan) = active {
                c.mode = plan.cfg.mode;
                c.flags = plan.cfg.flags;
                c.table_hbm_addr_lo = plan.cfg.table_hbm_addr_lo;
                c.table_hbm_addr_hi = plan.cfg.table_hbm_addr_hi;
                c.table_entries = plan.cfg.table_entries;
                c.router_hbm_off = plan.cfg.router_hbm_off;
                c.router_entries = plan.cfg.router_entries;
                c.win_msb = c.table_hbm_addr_hi;
                c.win_lsb = c.table_hbm_addr_lo >> 28;
                c.wd_seq_start = c.wd_seq;
            }
            if i == 1 && bad == 4 {
                c.patched_count += 1;
            }
            if i == 1 && bad == 5 {
                c.flags ^= 1;
            }
            f.write_all_at(&c.to_le_bytes(), addr(i, G2CF_MME_CTRL_DCCM_OFF))
                .unwrap();
            let mask = if i == 1 && bad == 1 { info ^ 1 } else { info };
            let status = u32::from(i == 1 && bad == 2);
            let ack = if i == 1 && bad == 3 {
                cmd | profile::ERROR
            } else {
                cmd
            };
            f.write_all_at(&mask.to_le_bytes(), at + 20).unwrap();
            f.write_all_at(&status.to_le_bytes(), at + 16).unwrap();
            f.write_all_at(&ack.to_le_bytes(), at + 12).unwrap();
        }
    }

    #[test]
    fn selectors_conserve_control_and_counters_across_both_mappings() {
        let (file, mut p) = fresh_pair();
        let keys = [(3, 7), (3, 8)];
        let a = plan(1, 0x0100_0000);
        let b = plan(2, 0x1200_0000);
        let install = p.plan_profiles(&[(keys[0], &a), (keys[1], &b)]).unwrap();
        let baseline = p.boot.map(|mut c| {
            c.wd_seq = 37;
            c
        });
        for (i, c) in baseline.iter().enumerate() {
            file.write_all_at(&c.to_le_bytes(), addr(i, G2CF_MME_CTRL_DCCM_OFF))
                .unwrap();
        }
        std::thread::scope(|scope| {
            scope.spawn(|| {
                respond(&file, baseline, 0x30000001, 0x00200001, None, 0);
                respond(&file, baseline, 0x31000002, 0x00600003, None, 0);
                respond(&file, baseline, 0x10000003, 0x00700003, Some(&a), 0);
                respond(&file, baseline, 0x11000004, 0x00710003, Some(&b), 0);
                respond(&file, baseline, 0x20000005, 0x00600003, None, 0);
                respond(&file, baseline, 0x50000006, 0, None, 0);
                respond(&file, baseline, 0x30000007, 0x00200001, None, 0);
                respond(&file, baseline, 0x50000008, 0, None, 0);
            });
            p.install_profiles(install).unwrap();
            assert!(p.has_profiles());
            assert!(p.plan_profiles(&[(keys[0], &a)]).is_err());
            assert!(p.apply_setup(a.cfg).is_err());
            assert!(p.select_profile((2, 7), baseline).is_err());
            let cur = p.select_profile(keys[0], baseline).unwrap();
            assert_eq!(cur[0].wd_seq_start, 37);
            assert!(p.profile_active(keys[0]));
            // SELECT never rewrites the previous INSTALL payload.
            for i in 0..2 {
                let retained = p.arc(i).unwrap().profile_port();
                assert_eq!(retained.table_hbm_addr_lo, b.cfg.table_hbm_addr_lo);
                assert_eq!(retained.run_range, 0x20001);
            }
            let selected = p.select_profile(keys[1], cur).unwrap();
            assert_eq!(selected[1].win_lsb, 1);
            p.evict_profiles().unwrap();
            assert!(!p.has_profiles() && !p.registered(keys[0]));
            let next = p.plan_profiles(&[(keys[0], &a)]).unwrap();
            p.install_profiles(next).unwrap();
            p.evict_profiles().unwrap();
        });
        assert_eq!(p.profiles.table.last_seq(), 8);
        assert_eq!(p.read().unwrap(), baseline);
    }

    #[test]
    fn uncompacted_entry_keeps_or_deselects_the_active_profile() {
        for fast in [false, true] {
            let (file, mut p) = fresh_pair();
            p.set_fast_profile_select(fast);
            let (key, a) = ((3, 7), plan(1, 0x0100_0000));
            let install = p.plan_profiles(&[(key, &a)]).unwrap();
            let boot = p.boot;
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    respond(&file, boot, 0x30000001, 0x00200001, None, 0);
                    respond(&file, boot, 0x10000002, 0x00300001, Some(&a), 0);
                    respond(&file, boot, 0x20000003, 0x00200001, None, 0);
                });
                p.install_profiles(install).unwrap();
                let cur = p.select_profile(key, boot).unwrap();
                for prior in [Some(cur), None] {
                    let kept = p.enter_uncompacted(prior, true).unwrap();
                    assert_eq!(kept, (cur, false));
                    assert!(p.profile_active(key));
                }
                assert_eq!(p.profiles.table.last_seq(), 2);
                let (stock, applied) = p.enter_uncompacted(Some(cur), false).unwrap();
                assert!(applied && !p.profile_active(key));
                assert_eq!(stock, boot);
            });
            for keep in [false, true] {
                let got = p.enter_uncompacted(None, keep).unwrap();
                assert_eq!(got, (boot, false));
            }
            assert_eq!(p.profiles.table.last_seq(), 3);
        }
    }

    #[test]
    fn bad_second_profile_ack_state_or_mirror_never_advances_shadow() {
        for bad in 1..=5 {
            let (file, mut p) = fresh_pair();
            let a = plan(1, 0x0100_0000);
            let install = p.plan_profiles(&[((2, 5), &a)]).unwrap();
            let boot = p.boot;
            std::thread::scope(|scope| {
                scope.spawn(|| respond(&file, boot, 0x30000001, 0x00200001, None, bad));
                assert!(p.install_profiles(install).is_err());
            });
            assert!(!p.has_profiles() && !p.registered((2, 5)));
            assert_eq!(p.profiles.table.last_seq(), 0);
        }
    }

    #[test]
    fn derive_profile_snapshot_updates_mirror_and_rejects_corrupt_inputs() {
        let (_file, p) = fresh_pair();
        let a = plan(2, 0x1200_0000);
        let mut baseline = p.boot;
        for c in &mut baseline {
            c.wd_seq = 41;
            c.patched_count = 17;
            c.skipped_count = 5;
            c.passthrough_count = 3;
            c.heartbeat = 99;
        }
        let mut select_cfg = a.cfg;
        select_cfg.wd_seq_start = 41;
        let selected = derive_profile_snapshot(p.layout, baseline, select_cfg, p.boot).unwrap();
        for (s, b) in selected.iter().zip(baseline) {
            assert_eq!(s.mode, MODE_BUCKET_V2);
            assert_eq!(s.flags, select_cfg.flags);
            assert_eq!(s.table_hbm_addr_lo, select_cfg.table_hbm_addr_lo);
            assert_eq!(s.table_hbm_addr_hi, select_cfg.table_hbm_addr_hi);
            assert_eq!(s.table_entries, select_cfg.table_entries);
            assert_eq!(s.router_hbm_off, select_cfg.router_hbm_off);
            assert_eq!(s.router_entries, select_cfg.router_entries);
            assert_eq!(s.wd_seq_start, 41);
            assert_eq!(s.wd_seq_end, 0);
            assert_eq!(s.sync_sob_lbu_addr, 0);
            assert_eq!(s.win_msb, G2CF_HBM_VA_PREFIX_VAL);
            assert_eq!(s.win_lsb, 1);
            assert_eq!(s.win_ofs, 0);
            assert_eq!(s.wd_seq, b.wd_seq);
            assert_eq!(s.patched_count, b.patched_count);
            assert_eq!(s.skipped_count, b.skipped_count);
            assert_eq!(s.passthrough_count, b.passthrough_count);
            assert_eq!(s.heartbeat, b.heartbeat);
        }

        // Deselect returns to mode 0 and restores the boot HBM2 window.
        let deselect_cfg = G2cfMmeCtrlV1::default();
        let deselected = derive_profile_snapshot(p.layout, selected, deselect_cfg, p.boot).unwrap();
        for (d, init) in deselected.iter().zip(p.boot) {
            assert_eq!(d.mode, MODE_PASSTHROUGH);
            assert_eq!(d.flags, 0);
            assert_eq!(d.table_entries, 0);
            assert_eq!(d.wd_seq_start, 0);
            assert_eq!(window(d), window(&init));
            assert_eq!(d.wd_seq, 41);
        }

        // Reject invalid cfg and corrupted baseline state.
        let mut bad_cfg = select_cfg;
        bad_cfg.mode = 99;
        assert!(derive_profile_snapshot(p.layout, baseline, bad_cfg, p.boot).is_err());

        let mut faulted = baseline;
        faulted[1].fault_code = 1;
        assert!(derive_profile_snapshot(p.layout, faulted, select_cfg, p.boot).is_err());

        let mut bad_caps = baseline;
        bad_caps[0].caps ^= 1;
        assert!(derive_profile_snapshot(p.layout, bad_caps, select_cfg, p.boot).is_err());
    }

    #[test]
    fn fast_profile_select_skips_warm_readback_and_surfaces_mismatch_on_next_read() {
        let keys = [(4, 1), (4, 2)];
        let a = plan(1, 0x0100_0000);
        let b = plan(2, 0x1200_0000);

        // Default (fast_select = false): bad G2M1 mirror (bad=5) is rejected at warm SELECT.
        {
            let (file, mut p) = fresh_pair();
            let install = p.plan_profiles(&[(keys[0], &a), (keys[1], &b)]).unwrap();
            let boot = p.boot;
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    respond(&file, boot, 0x30000001, 0x00200001, None, 0);
                    respond(&file, boot, 0x31000002, 0x00600003, None, 0);
                    respond(&file, boot, 0x10000003, 0x00700003, Some(&a), 5);
                });
                p.install_profiles(install).unwrap();
                assert!(p.select_profile(keys[0], boot).is_err());
            });
            assert!(!p.profile_active(keys[0]));
        }

        // Opt-in fast_select = true: warm SELECT and DESELECT skip G2M1 readback and
        // derive the snapshot; the next live read (matching drain/G2R1 check_pair)
        // catches the G2M1 mismatch.
        {
            let (file, mut p) = fresh_pair();
            p.set_fast_profile_select(true);
            let install = p.plan_profiles(&[(keys[0], &a), (keys[1], &b)]).unwrap();
            let boot = p.boot;
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    respond(&file, boot, 0x30000001, 0x00200001, None, 0);
                    respond(&file, boot, 0x31000002, 0x00600003, None, 0);
                    // Clean warm SELECT slot 0, then corrupted G2M1 mirror (bad=5) on slot 1.
                    respond(&file, boot, 0x10000003, 0x00700003, Some(&a), 0);
                    respond(&file, boot, 0x11000004, 0x00710003, Some(&b), 5);
                    // Warm DESELECT with corrupted G2M1 mirror (bad=5) also uses derived snapshot.
                    respond(&file, boot, 0x20000005, 0x00600003, None, 5);
                });
                p.install_profiles(install).unwrap();
                let s0 = p.select_profile(keys[0], boot).unwrap();
                assert_eq!(s0[0].table_hbm_addr_lo, a.cfg.table_hbm_addr_lo);
                assert!(p.profile_active(keys[0]));

                // Derived snapshot succeeds despite corrupted G2M1 mirror in memfd.
                let s1 = p.select_profile(keys[1], s0).unwrap();
                assert_eq!(s1[1].table_hbm_addr_lo, b.cfg.table_hbm_addr_lo);
                assert_eq!(s1[1].win_lsb, 1);
                assert!(p.profile_active(keys[1]));
                // Subsequent live read (same check_pair used on drain/G2R1) catches it!
                assert!(p.read().is_err());

                let d = p.deselect_profile(s1).unwrap();
                assert_eq!(d[0].mode, MODE_PASSTHROUGH);
                assert!(!p.profile_active(keys[1]));
                assert!(p.read().is_err());
            });
        }

        // Fast mode still rejects bad ack, status, or state_info at warm SELECT without
        // advancing shadow state.
        for bad in 1..=3 {
            let (file, mut p) = fresh_pair();
            p.set_fast_profile_select(true);
            let install = p.plan_profiles(&[(keys[0], &a)]).unwrap();
            let boot = p.boot;
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    respond(&file, boot, 0x30000001, 0x00200001, None, 0);
                    respond(&file, boot, 0x10000002, 0x00300001, Some(&a), bad);
                });
                p.install_profiles(install).unwrap();
                assert!(p.select_profile(keys[0], boot).is_err());
            });
            assert!(!p.profile_active(keys[0]));
            assert_eq!(p.profiles.table.last_seq(), 1);
        }

        // Fast mode NEVER skips full readback on INSTALL or EVICT (including the
        // internal deselect performed by evict_profiles).
        {
            let (file, mut p) = fresh_pair();
            p.set_fast_profile_select(true);
            let install = p.plan_profiles(&[(keys[0], &a)]).unwrap();
            let boot = p.boot;
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    respond(&file, boot, 0x30000001, 0x00200001, None, 5);
                });
                assert!(p.install_profiles(install).is_err());
            });
            assert!(!p.has_profiles());
        }
        {
            let (file, mut p) = fresh_pair();
            p.set_fast_profile_select(true);
            let install = p.plan_profiles(&[(keys[0], &a)]).unwrap();
            let boot = p.boot;
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    respond(&file, boot, 0x30000001, 0x00200001, None, 0);
                    respond(&file, boot, 0x10000002, 0x00300001, Some(&a), 0);
                    // Corrupt G2M1 mirror during evict_profiles()'s internal deselect.
                    respond(&file, boot, 0x20000003, 0x00200001, None, 5);
                });
                p.install_profiles(install).unwrap();
                let _s0 = p.select_profile(keys[0], boot).unwrap();
                assert!(p.evict_profiles().is_err());
            });
        }
    }
}
