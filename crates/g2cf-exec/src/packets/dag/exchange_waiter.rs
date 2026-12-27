// SPDX-License-Identifier: MIT OR Apache-2.0
//! Static compute eDMA arrival lists. No NIC command or WD is issued here.
use super::*;
use validate::ScheduleStep::{self, Single};

impl Operation {
    pub(crate) fn is_edma_wait(&self) -> bool {
        matches!(self, Self::ExternalWait(w) if w.waiter == ExchangeWaiter::ComputeEdma(0))
    }

    pub(crate) fn uses_compute_edma(&self) -> bool {
        matches!(self, Self::Edma(_)) || self.is_edma_wait()
    }
}

// Each dependency and the arrival take an arm/fence. Allow one timestamp,
// one subtraction, three trigger clears, one release and one final receipt.
pub(super) fn pages(deps: usize) -> Result<usize> {
    let bytes = deps
        .checked_mul(24)
        .and_then(|n| n.checked_add(24 + 7 * 16))
        .filter(|&n| n < 8192)
        .ok_or(PacketError::Length)?;
    Ok(((bytes * edma::RANKS).next_multiple_of(256) + edma::LIST_BYTES).div_ceil(PAGE))
}

impl Dag {
    // Exact siblings of one signal can run under one ALLOC_BARRIER_V2.
    // In particular the loaded qualification issues the GEMM and optional
    // TPC copy alongside the wait, with no intervening MME retirement list.
    pub(super) fn stage_edma_wait(
        &mut self,
        nodes: &[Node],
        schedule: &[ScheduleStep],
        validated: &validate::ValidatedGraph,
        pool: &SyncPool,
        signals: &mut Signals,
    ) -> Result<usize> {
        let Some(offset) = schedule
            .iter()
            .take(3)
            .position(|step| matches!(*step, Single(i) if nodes[i].op.is_edma_wait()))
        else {
            return Ok(0);
        };
        let Single(id) = schedule[offset] else {
            return Err(PacketError::Job);
        };
        let node = &nodes[id];
        let Operation::ExternalWait(wait) = &node.op else {
            return Err(PacketError::Job);
        };
        let mut jobs = Vec::with_capacity(3);
        let mut siblings = Vec::new();
        for &step in &schedule[..offset] {
            let Single(i) = step else { return Ok(0) };
            if nodes[i].after != node.after
                || !matches!(&node.after[..], [s]
                if matches!(nodes[*s].op, Operation::ExternalSignal(_)))
            {
                return Ok(0);
            }
            let group = match &nodes[i].op {
                Operation::Gemm(g) if g.tile_count() == 1 => Group::Mme,
                Operation::Tpc(_) => Group::Tpc,
                _ => return Ok(0),
            };
            if siblings.iter().any(|&(_, g)| g == group) {
                return Ok(0);
            }
            siblings.push((i, group));
        }
        for &(i, group) in &siblings {
            let gates = signals.gates(pool, group, &node.after, None)?;
            self.work(&nodes[i].op, gates)?;
            let Some(Dispatch::Single(job, d, s)) = self.dispatches.pop() else {
                return Err(PacketError::Job);
            };
            jobs.push((job, d, s));
        }

        // Tier B dcore0_edma0_qm_regs.h and sob_objs_regs.h. The same
        // CP4 owns row 642 for copies, predecessor gates and the arrival.
        // Each fence consumes the credit before the next arm on that row.
        let mut programs: [Vec<u32>; edma::RANKS] = std::array::from_fn(|_| Vec::new());
        let leader = &mut programs[0];
        for &dep in &node.after {
            let (sob, target) = signals.targets[dep];
            let plan = pool.monitor_plan(sob, edma::FIRST_MON, target, Group::Edma, None)?;
            leader.extend(pool.arm_message(&plan, 0));
            leader.extend(qman_fence3());
        }
        let previous = wait
            .exchange_id
            .checked_sub(1)
            .filter(|_| !validated.two_in_flight)
            .map(|k| validated.exchange_sigs[usize::from(k)]);
        Self::arrival(
            leader,
            wait,
            previous,
            pool,
            pool.first_monitor() + edma::FIRST_MON,
        )?;

        // Only rank zero consumes arr. Order all five rank receipts behind
        // this release, so a later idle stripe cannot satisfy an older copy.
        self.edma_bank_counter = self
            .edma_bank_counter
            .checked_add(1)
            .filter(|&n| n <= 0x7fff)
            .ok_or(PacketError::Sync)?;
        leader.extend(pool.signal(edma::SOB_SECONDARY)?);
        let words = leader.len();
        let release = pool.monitor_plan(
            edma::SOB_SECONDARY,
            edma::FIRST_MON,
            self.edma_bank_counter,
            Group::Edma,
            None,
        )?;
        for (rank, program) in programs.iter_mut().enumerate() {
            if rank != 0 {
                program.extend(pool.arm_message(&release, rank));
                program.extend(qman_fence3());
                while program.len() < words {
                    program.extend(qman_nop());
                }
            }
            program.extend(pool.signal(edma::SOB)?);
        }
        let bytes = u32::try_from(programs[0].len() * 4).map_err(|_| PacketError::Length)?;
        engine::check_program_length(bytes)?;
        let job = self.stage_edma_programs(bytes, &programs)?;
        self.edma_counter = advance(self.edma_counter, Group::Edma)?;
        signals.targets[id] = (edma::SOB, self.edma_counter);
        self.dispatches.push(match jobs.as_slice() {
            [] => Dispatch::Single(job, 1, 1),
            [a] => Dispatch::Independent([*a, (job, 1, 1)]),
            [a, b] => Dispatch::Three([*a, *b, (job, 1, 1)]),
            _ => return Err(PacketError::Job),
        });
        for (i, group) in siblings {
            self.emit_signal(pool, group, i, &mut signals.targets)?;
        }
        Ok(offset + 1)
    }
}
