// SPDX-License-Identifier: MIT OR Apache-2.0
//! Consecutive TPC work on the stock compute scheduler. Never reuse a
//! context slot within a list or introduce a host-visible intermediate.
use super::*;
use crate::packets::engine::{ALL, CHUNK_WORDS, NOP, SWITCH, YIELD, finish_chunk};
use validate::ScheduleStep;

// Tier B gaudi2_arc_eng_packets.h, WD_CTXT_COUNT and tpc_wd_ctxts_t.
pub(super) const SLOTS: usize = 8;
// Each MME CP has room for predecessor arms and 12 release messages.
const RELAY_INPUTS: usize = (CONTEXT / 2 - 12 * 16) / 24;

pub(super) struct Run<'a> {
    pub work: Vec<&'a Launch>,
    pub incoming: Vec<usize>,
    pub outgoing: Vec<usize>,
}

impl<'a> chains::Grouped<'a> {
    // A train is a consecutive prefix in the validated order. Every outside
    // dependency has already executed. Wait on their union at the head.
    // Internal virtual waits order all work, including independent siblings.
    pub(super) fn tpc_run(&self, schedule: &[ScheduleStep]) -> Option<Run<'a>> {
        if !matches!(
            self.fusion,
            Some((
                Fusion::Trains
                    | Fusion::Independent
                    | Fusion::FastSync
                    | Fusion::WidePairs
                    | Fusion::LongRuns
                    | Fusion::ShortPrograms,
                _
            ))
        ) || schedule.len() < 2
        {
            return None;
        }
        let mut ids = Vec::new();
        let mut work = Vec::new();
        let mut incoming = Vec::new();
        for &step in schedule.iter().take(SLOTS) {
            let ScheduleStep::Single(id) = step else {
                break;
            };
            let Operation::Tpc(t) = &self.nodes[id].op else {
                break;
            };
            if work
                .last()
                .is_some_and(|&previous| t.requires_fresh_list(previous))
            {
                break;
            }
            let old = incoming.len();
            for &dep in &self.nodes[id].after {
                if !ids.contains(&dep) && !incoming.contains(&dep) {
                    incoming.push(dep);
                }
            }
            if incoming.len() > RELAY_INPUTS {
                incoming.truncate(old);
                break;
            }
            ids.push(id);
            work.push(t);
        }
        if ids.len() < 2 {
            return None;
        }
        // Only the edges entirely inside this list can lose their private
        // signal. An external consumer always waits for the whole train.
        let outgoing = ids
            .iter()
            .copied()
            .filter(|&id| {
                let local = ids
                    .iter()
                    .filter(|&&j| self.nodes[j].after.contains(&id))
                    .count();
                self.consumers[id] > local
            })
            .collect();
        Some(Run {
            work,
            incoming,
            outgoing,
        })
    }
}

// Tier B virt_sob_ids_t and tpc_wd_ctxt_t. The first emitted signal is
// (offset 0, threshold 32). Later increments rotate to the next offset.
// The dependency is also a delta, relative to the previous TPC wait.
fn context(t: &Launch, index: usize) -> [u32; 22] {
    let mut wd = *t.context();
    if index != 0 {
        wd[15] |= 1 << 16; // VIRTUAL_SOB_INDEX_TPC
        wd[16] = 1 << 16;
        wd[17] = if index == 1 { 32 } else { 1 };
    }
    wd
}

fn lists(lengths: &[u32]) -> Result<Vec<u32>> {
    if !(2..=SLOTS).contains(&lengths.len()) {
        return Err(PacketError::Length);
    }
    let start = ((CHUNK_WORDS as u32 * 4) << 8) | (1 << 5);
    let mut words = vec![start, NOP | SWITCH];
    let bytes = Group::Tpc.context_bytes();
    for id in 0..lengths.len() as u32 {
        let offset = id * bytes;
        words.extend([3 | YIELD | (2 << 5) | (bytes << 8) | (offset << 18), offset]);
    }
    for id in 0..lengths.len() {
        // Match the observed eight-slot schedule. Consume one DMA before
        // yielding the parser when the context ring is completely full.
        let handoff = if id == 0 && lengths.len() == SLOTS {
            0
        } else {
            YIELD
        };
        words.push(2 | handoff | (1 << 5) | ((id as u32) << 11));
    }
    finish_chunk(&mut words);
    words.push(start);
    let mut offset = 0;
    for &len in lengths {
        engine::check_program_length(len)?;
        words.extend([5 | YIELD | (ALL << 8) | (len << 16) | (1 << 29), offset]);
        offset += len;
    }
    words.push(NOP | SWITCH);
    finish_chunk(&mut words);
    Ok(words)
}

impl Dag {
    /// Like [`Self::new_fused`], also batching adjacent stock TPC nodes
    /// into ordered lists of two to eight WDs. Use the same stock pools
    /// and verified mappings as for fused MME → TPC → MME chains.
    pub fn new_tpc_trains(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::stock(
            nodes,
            buffers,
            commands,
            kernels,
            pool,
            Signaling::Fused {
                table: None,
                depth: 0,
                policy: Fusion::Trains,
            },
        )
    }

    /// Work descriptor counts of the multi-WD TPC lists in schedule order.
    pub fn tpc_train_lengths(&self) -> &[u8] {
        &self.tpc_train_lengths
    }

    pub(super) fn stage_tpc_run(
        &mut self,
        work: &[&Launch],
        mut programs: Vec<u32>,
    ) -> Result<Job> {
        if let [launch] = work {
            let (prog, used) = launch.program_with_bases(self.compile_bases.as_ref())?;
            if used {
                self.dynamic_active_groups |= dynamic_bases::GROUP_BIT_TPC;
            }
            programs.extend(prog);
            return self.stage_page(Group::Tpc, &programs, false, Some(launch.context()));
        }
        if !(2..=SLOTS).contains(&work.len()) {
            return Err(PacketError::Length);
        }
        let mut sequence = crate::tpc::LaunchSequence::default();
        let mut lengths = Vec::with_capacity(work.len());
        let mut offset = 0;
        for launch in work {
            let used = sequence.append_with_bases(
                launch,
                &mut programs,
                self.compile_bases.as_ref(),
            )?;
            if used {
                self.dynamic_active_groups |= dynamic_bases::GROUP_BIT_TPC;
            }
            lengths.push((programs.len() - offset) as u32 * 4);
            offset = programs.len();
        }
        let context_offset = programs.len() * 4;
        for (i, t) in work.iter().enumerate() {
            programs.extend(context(t, i));
        }
        programs.resize(programs.len().next_multiple_of(CHUNK_WORDS), 0);
        let ecb_offset = programs.len() * 4;
        programs.extend(lists(&lengths)?);
        let bytes = (programs.len() * 4).next_multiple_of(PAGE);
        let offset = self.image.len();
        let span = self
            .storage
            .subspan(offset as u64, bytes as u64)
            .map_err(|_| PacketError::CommandSpace)?;
        let base = span.address();
        let job = Job {
            group: Group::Tpc,
            program: base,
            program_bytes: lengths[0],
            context: Some(base + context_offset as u64),
            ecb: (base + ecb_offset as u64) as u32,
            per_engine: false,
            completions: Group::Tpc.expected_completions(),
        };
        job.validate()?;
        self.image.resize(offset + bytes, 0);
        chain::write_words(&mut self.image[offset..], &programs)?;
        self.tpc_train_lengths.push(work.len() as u8);
        Ok(job)
    }
}
