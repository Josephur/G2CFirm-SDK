// SPDX-License-Identifier: MIT OR Apache-2.0
//! Idle-only, per-owner retained Compact table management.
use super::*;

fn replay_in_phase(current: u32, start: u32, width: u32, reset: bool) -> bool {
    width != 0
        && if reset {
            start == 0 && current == 0
        } else {
            current.checked_add(width).is_some()
                && current
                    .checked_sub(start)
                    .is_some_and(|d| d.is_multiple_of(width))
        }
}

impl DagSession {
    /// Whether both live engines passed the G2P1 boot and capability checks.
    /// Returns false on an unsupported image or a tainted session.
    pub fn supports_compact_profiles(&self) -> bool {
        self.state.check_healthy().is_ok() && self.mme.as_ref().is_some_and(Pair::supports_profiles)
    }

    /// Retain a set of 1..=16 distinct prepared Compact tables (512 records
    /// total) on both MME ARCs. Requires the G2P1-capable reports image.
    ///
    /// The complete set is validated before publishing any request. While
    /// installed, only the registered Compact programs and ordinary stock
    /// graphs may run. A switch includes both selector acknowledgements and
    /// exact readback of both control blocks. A same-program replay needs no
    /// selector write while the cursor remains aligned and has room.
    ///
    /// Use [`Self::evict_compact_profiles`] to replace the set. Releasing a
    /// registered program or resetting the command pool evicts the entire set.
    pub fn install_compact_profiles(&mut self, programs: &[&PreparedDag]) -> Result<()> {
        self.state.validate_sequence(programs)?;
        self.state.clear_carried_idle();
        if programs.len() > g2cf_proto::mme_indirect::profile::SLOTS {
            return Err("too many retained MME profiles".into());
        }
        let mut entries = Vec::with_capacity(programs.len());
        for p in programs {
            let plan = p
                .graph
                .compact_plan()
                .ok_or("retained profiles require Compact graphs")?;
            entries.push(((p.generation, p.slot_id), plan));
        }
        let install = self
            .mme
            .as_ref()
            .ok_or("no MME profile owner")?
            .plan_profiles(&entries)?;
        let result = (|| {
            check_sobs(self.sync.all_counters(), [0; 2])?;
            for p in programs {
                self.verify_program(p)?;
            }
            self.active_compact_table = None;
            self.mme
                .as_mut()
                .ok_or("missing MME profile owner")?
                .install_profiles(install)
        })();
        result.inspect_err(|_| self.taint_and_restore())
    }

    /// Deselect and erase all retained tables on both MME ARCs while idle.
    /// Prepared programs stay live and can be installed again. Empty sets are
    /// a no-op. Any acknowledgement or readback failure taints the session.
    pub fn evict_compact_profiles(&mut self) -> Result<()> {
        self.state.check_healthy()?;
        self.state.clear_carried_idle();
        if !self.mme.as_ref().is_some_and(Pair::has_profiles) {
            return Ok(());
        }
        self.active_compact_table = None;
        let result = check_sobs(self.sync.all_counters(), [0; 2]).and_then(|()| {
            self.mme
                .as_mut()
                .ok_or("missing MME profile owner")?
                .evict_profiles()
        });
        result.inspect_err(|_| self.taint_and_restore())
    }

    pub(super) fn prepare_profile<const PROFILE: bool>(
        &mut self,
        program: &PreparedDag,
        prior: Option<[G2cfMmeCtrlV1; 2]>,
        profile: &mut RunProfile,
    ) -> Result<[G2cfMmeCtrlV1; 2]> {
        let pair = self.mme.as_mut().ok_or("missing MME profile owner")?;
        let mut cur = prior.map_or_else(|| pair.read_setup(), Ok)?;
        if cur[0].wd_seq != cur[1].wd_seq {
            return Err("MME cursors diverged before profile activation".into());
        }
        let Some(plan) = program.graph.compact_plan() else {
            self.active_compact_table = None;
            let active = pair.active_config();
            if active.mode == MODE_PASSTHROUGH && active.flags == 0 {
                return Ok(cur);
            }
            let start = PROFILE.then(Instant::now);
            let snapshot = pair.deselect_profile(cur)?;
            if let Some(t) = start {
                profile.mme_apply = t.elapsed();
            }
            return Ok(snapshot);
        };
        let key = (program.generation, program.slot_id);
        let mut expected = plan.cfg;
        expected.wd_seq_start = pair.active_config().wd_seq_start;
        if pair.profile_active(key)
            && pair.same_active_config(expected)
            && replay_in_phase(
                cur[0].wd_seq,
                expected.wd_seq_start,
                plan.total_mme_wds,
                plan.resets_wd_seq,
            )
        {
            return Ok(cur);
        }
        if !plan.resets_wd_seq && cur[0].wd_seq.checked_add(plan.total_mme_wds).is_none() {
            self.active_compact_table = None;
            let start = PROFILE.then(Instant::now);
            let drained = self.reset_mme_wd_seq()?;
            let reset = self
                .mme
                .as_mut()
                .ok_or("missing MME profile owner")?
                .read_setup()?;
            check_activation(cur, reset, true)?;
            cur = reset;
            if let Some(t) = start {
                profile.reset_submit_to_drain = drained;
                profile.mme_reset = t.elapsed();
            }
        }
        let start = PROFILE.then(Instant::now);
        let next = self
            .mme
            .as_mut()
            .ok_or("missing MME profile owner")?
            .select_profile(key, cur)?;
        if let Some(t) = start {
            profile.mme_apply = t.elapsed();
        }
        self.active_compact_table = None;
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn profile_replay_requires_alignment_and_a_full_next_pass() {
        assert!(replay_in_phase(0, 0, 1, true));
        assert!(!replay_in_phase(1, 0, 1, true));
        assert!(!replay_in_phase(0, 1, 1, true));
        assert!(!replay_in_phase(0, 0, 0, false));
        assert!(replay_in_phase(50, 16, 17, false));
        assert!(!replay_in_phase(51, 16, 17, false));
        assert!(!replay_in_phase(2, 3, 1, false));
        assert!(replay_in_phase(u32::MAX - 17, u32::MAX - 34, 17, false));
        assert!(!replay_in_phase(u32::MAX, u32::MAX - 34, 17, false));
    }
}
