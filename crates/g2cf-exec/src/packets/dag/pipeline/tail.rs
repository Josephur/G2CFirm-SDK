// SPDX-License-Identifier: MIT OR Apache-2.0
//! Append a whole Compact train to a list in validated order.
//! A publisher, when present, is the latest TPC and is covered by a
//! nonzero virtual wait on the first routed MME descriptor on both CPs.
use super::*;
use g2cf_proto::mme_indirect::{
    COMPACT_RUN_BYTES, COMPACT_SLOT_BYTES, CTRL_FLAG_COMPACT_BUCKETS, CTRL_FLAG_WAIT_VIRT_TPC_SOB,
    G2cfMmeCompactRun, MODE_BUCKET_V2,
};

impl Batch {
    pub(super) fn try_train(
        &mut self,
        dag: &Dag,
        nodes: &[Node],
        next: Option<ScheduleStep>,
    ) -> Result<Option<ScheduleStep>> {
        self.try_train_with_deps(dag, nodes, next, None)
    }

    pub(in super::super) fn try_train_with_deps(
        &mut self,
        dag: &Dag,
        nodes: &[Node],
        next: Option<ScheduleStep>,
        mme_after: Option<&[usize]>,
    ) -> Result<Option<ScheduleStep>> {
        let Some(step) = next else {
            return Ok(None);
        };
        let (id, writer) = match step {
            ScheduleStep::Single(id) => (id, None),
            ScheduleStep::FusedTpcCompact { tpc, compact } => (compact, Some(tpc)),
        };
        let plan = dag.compact.as_ref().ok_or(PacketError::Sync)?;
        let Operation::CompactMme(train) = &nodes[id].op else {
            return Err(PacketError::Job);
        };
        let m = self.lanes[M].wds;
        if plan.resets_wd_seq || m + train.slots() as usize > LONG_LIMIT {
            return Ok(None);
        }
        let start = dag
            .issued_mme_wds
            .checked_add(m as u32)
            .ok_or(PacketError::Length)?;
        verify_train(plan, train, start, writer.is_some())?;

        if let Some(tpc) = writer {
            let Operation::Tpc(launch) = &nodes[tpc].op else {
                return Err(PacketError::Job);
            };
            // Never infer an ARC publication wait from an MME fence or
            // merely from the position of the writer in the input graph.
            if !nodes[id].after.contains(&tpc) {
                return Err(PacketError::Sync);
            }
            if self.lanes[T].ids.len() == LONG_LIMIT {
                return Ok(None);
            }
            if let Some(&prev) = self.lanes[T].ids.last() {
                let Operation::Tpc(previous) = &nodes[prev].op else {
                    return Err(PacketError::Job);
                };
                if launch.requires_fresh_list(previous) {
                    return Ok(None);
                }
            }
            self.add(tpc, &nodes[tpc], T)?;
        }

        let before = self.lanes[M].waited[T];
        let base = self.lanes[M].contexts.len();
        self.add_with_deps(id, &nodes[id], mme_after.unwrap_or(&nodes[id].after), M)?;
        let tpc_count = self.lanes[T].ids.len() as u32;
        let mme = &mut self.lanes[M];
        if writer.is_some() {
            // The firmware accumulates low-half deltas before polling
            // the selected virtual TPC slot and invalidating route data.
            let wd = &mme.contexts[base..];
            let actual = virt_sob_value(T, before)? + (wd[2] & 0xffff);
            if wd[1] & (1 << 24) == 0
                || before >= tpc_count
                || actual != virt_sob_value(T, tpc_count)?
                || mme.waited[T] != tpc_count
            {
                return Err(PacketError::Sync);
            }
        }
        // A zero-row descriptor retains its signal. A train consumer
        // must wait for the last physical slot, not just the first.
        let extra = train.slots().checked_sub(1).ok_or(PacketError::Job)?;
        let ordinal = mme.ordinals.last_mut().ok_or(PacketError::Job)?;
        *ordinal = ordinal.checked_add(extra).ok_or(PacketError::Length)?;
        virt_sob_value(M, *ordinal)?;
        mme.routed = mme
            .routed
            .checked_add(train.slots())
            .ok_or(PacketError::Length)?;
        for _ in 1..train.slots() {
            mme.wds += 1;
            mme.contexts.extend(mme_context(CMD_COMMIT));
        }
        Ok(Some(step))
    }
}

// validate::order constructs this sealed plan. Reconcile the physical
// cursor with the original train before emitting any shorter routed WDs.
pub(in super::super) fn verify_train(
    plan: &DagCompactPlan,
    train: &CompactTrain,
    start: u32,
    publisher: bool,
) -> Result<()> {
    let end = start
        .checked_add(train.slots())
        .ok_or(PacketError::Length)?;
    let flags = CTRL_FLAG_COMPACT_BUCKETS | CTRL_FLAG_WAIT_VIRT_TPC_SOB;
    if end > plan.total_mme_wds
        || plan.cfg.mode != MODE_BUCKET_V2
        || plan.cfg.flags & !flags != 0
        || plan.cfg.flags & CTRL_FLAG_COMPACT_BUCKETS == 0
        || (publisher && plan.cfg.flags & CTRL_FLAG_WAIT_VIRT_TPC_SOB == 0)
        || plan.cfg.router_entries != plan.total_mme_wds
        || train.slots() as usize != train.plans().len()
        || plan.table_bytes.len() != plan.cfg.table_entries as usize * COMPACT_RUN_BYTES
        || u64::from(plan.cfg.router_hbm_off) + u64::from(start) * COMPACT_SLOT_BYTES as u64
            != u64::from(DagCompactPlan::router_hbm_off(train.routes().address()))
    {
        return Err(PacketError::Sync);
    }
    let mut offset = 0;
    let mut expected = train.runs().iter();
    for raw in plan.table_bytes.chunks_exact(COMPACT_RUN_BYTES) {
        let run = G2cfMmeCompactRun::from_le_bytes(raw).map_err(|_| PacketError::Job)?;
        if run.end <= offset || run.end > plan.total_mme_wds {
            return Err(PacketError::Sync);
        }
        if offset < start {
            if run.end > start {
                return Err(PacketError::Sync);
            }
        } else {
            let mut want = *expected.next().ok_or(PacketError::Sync)?;
            want.end = start.checked_add(want.end).ok_or(PacketError::Length)?;
            if run != want {
                return Err(PacketError::Sync);
            }
            if run.end == end && expected.len() == 0 {
                return Ok(());
            }
        }
        offset = run.end;
    }
    Err(PacketError::Sync)
}
