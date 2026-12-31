// SPDX-License-Identifier: MIT OR Apache-2.0
//! Per-rank timestamps around the leading static fence and one work descriptor.
//! Re-encode each marked work ECB and require an exact match before splitting it.
//! Static synchronization relays remain unmarked. They are copied unchanged,
//! outside worker intervals, without revalidating their internal programs.
//! A second WD, a second eDMA bank or an ARC virtual wait could otherwise leave
//! an unmarked dependency inside the post-entry interval. Dynamic contexts,
//! data registers, yield points and the original program bytes stay in place.
//! CP1's marker follows its own acknowledgement. CP0 can still be retiring
//! the shared counter. Neither marker describes a physical engine boundary.

use super::super::engine::{CHUNK_WORDS, NOP, SWITCH, YIELD, finish_chunk, qman_timestamp};
use super::*;

// The HL-225 timestamp store changes the low four bytes of a marker
// line. A separate nonzero word catches wider stores on every replay.
pub(crate) const SPLIT_CANARY: u32 = 0x2547_a60b;

const CHUNK: usize = CHUNK_WORDS * 4;

mod gates;
use gates::{check_mme_entry_gates, check_tpc_entry_fence};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SplitWorkerSlot {
    pub dispatch: usize,
    pub group: Group,
    pub rank: u32,
    pub pre_offset: usize,
    pub post_fence_offset: Option<usize>,
    pub end_offset: usize,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl SplitWorkerSlot {
    pub(crate) fn valid_rank(self) -> bool {
        self.rank < self.group.engines()
    }
}

struct JobPlan {
    bytes: usize,
    ecb: usize,
    split_bytes: usize,
}

impl JobPlan {
    const EMPTY: Self = Self {
        bytes: 0,
        ecb: 0,
        split_bytes: 0,
    };

    fn has_split(&self) -> bool {
        self.split_bytes != 0
    }

    fn sample_stride(&self) -> usize {
        if self.has_split() { 384 } else { 256 }
    }
}

fn read_u32_words(bytes: &[u8]) -> Result<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(PacketError::Length);
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect())
}

fn write_canary_line(dst: &mut [u8], offset: usize) -> Result<()> {
    let guard = dst
        .get_mut(offset + 4..offset + 8)
        .ok_or(PacketError::Length)?;
    guard.copy_from_slice(&SPLIT_CANARY.to_le_bytes());
    Ok(())
}

// After checking the original one-WD list with engine::lists, use its
// sole STATIC_DESC_V2 and offset verbatim, including the CP selection.
fn descriptor(list: &[u8]) -> Result<(u32, u32)> {
    let mut w = list
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    Ok((
        w.nth(1).ok_or(PacketError::Length)?,
        w.next().ok_or(PacketError::Length)?,
    ))
}

fn stamp_split_single(
    (desc0, off0): (u32, u32),
    rel: u32,
    split_bytes: usize,
    ranks: std::ops::Range<u32>,
) -> Result<Vec<u32>> {
    let mut out = vec![0];
    let mut push = |desc, offset| {
        if out.len() % CHUNK_WORDS == CHUNK_WORDS - 1 {
            finish_chunk(&mut out);
        }
        out.extend([desc, offset]);
    };
    const STAMP: u32 = 5 | (16 << 16) | (1 << 29);
    let pkt_stride = if split_bytes != 0 { 48 } else { 32 };
    let end_pkt_off = if split_bytes != 0 { 32 } else { 16 };

    for rank in ranks.clone() {
        push(
            STAMP | (rank << 8),
            rel.checked_add(rank * pkt_stride)
                .ok_or(PacketError::Address)?,
        );
    }

    if split_bytes != 0 {
        let orig_size = ((desc0 >> 16) & 0x1fff) as usize;
        let work_size = orig_size
            .checked_sub(split_bytes)
            .ok_or(PacketError::Length)?;
        engine::check_program_length(split_bytes as u32)?;
        engine::check_program_length(work_size as u32)?;
        let fence_desc = (desc0 & !(YIELD | (0x1fff << 16))) | ((split_bytes as u32) << 16);
        let work_desc = (desc0 & !(0x1fff << 16)) | ((work_size as u32) << 16);
        let work_off = off0
            .checked_add(split_bytes as u32)
            .ok_or(PacketError::Address)?;
        push(fence_desc, off0);
        for rank in ranks.clone() {
            push(
                STAMP | (rank << 8),
                rel.checked_add(rank * pkt_stride + 16)
                    .ok_or(PacketError::Address)?,
            );
        }
        push(work_desc, work_off);
    } else {
        push(desc0, off0);
    }

    for rank in ranks {
        push(
            STAMP | (rank << 8),
            rel.checked_add(rank * pkt_stride + end_pkt_off)
                .ok_or(PacketError::Address)?,
        );
    }

    out.push(NOP | SWITCH);
    if !out.len().is_multiple_of(CHUNK_WORDS) {
        finish_chunk(&mut out);
    }
    out[0] = ((out.len() as u32 * 4) << 8) | (1 << 5);
    Ok(out)
}

fn check_dispatch_admissible(dispatch: &Dispatch) -> Result<&[(Job, u32, u32)]> {
    match dispatch {
        Dispatch::Single(..) => Ok(&[]),
        Dispatch::ExternalSignal(_) | Dispatch::ExternalWait(_) => Err(PacketError::Sync),
        Dispatch::Independent(pair) => Ok(pair),
        Dispatch::Three(triple) => Ok(triple),
        Dispatch::Fused(pair) => {
            if pair
                .iter()
                .all(|(j, ..)| j.context.is_none() && j.group != Group::Edma)
            {
                Ok(&[])
            } else {
                Err(PacketError::Sync)
            }
        }
        Dispatch::Pipeline(_) | Dispatch::Prefixed(_) | Dispatch::Forward(_) => {
            Err(PacketError::Sync)
        }
    }
}

impl Dag {
    fn check_dag_admissible(&self) -> Result<()> {
        // Replays of output updates are not qualified.
        if self.updates_outputs {
            return Err(PacketError::Job);
        }
        if self.compact.is_some()
            || self.edma_bank_counter != 0
            || !self.tpc_train_lengths.is_empty()
            || self
                .dispatch_map
                .iter()
                .any(|info| matches!(info, DispatchInfo::Work { tile, .. } if *tile > 0))
        {
            return Err(PacketError::Sync);
        }
        Ok(())
    }

    fn trace_bytes(&self, address: u64, len: usize) -> Result<&[u8]> {
        let offset = address
            .checked_sub(self.storage.address())
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(PacketError::Address)?;
        self.image
            .get(offset..)
            .and_then(|rest| rest.get(..len))
            .ok_or(PacketError::Length)
    }

    // See mme_wd_ctxt_t and tpc_wd_ctxt_t in gaudi2_arc_eng_packets.h.
    // Only a canonical, wait-free context is admitted. Count TPC boxes from
    // the grid, since idle ranks may produce zero-length intervals.
    fn check_context(&self, job: &Job) -> Result<()> {
        let address = job.context.ok_or(PacketError::Job)?;
        let wd = read_u32_words(self.trace_bytes(address, job.group.context_bytes() as usize)?)?;
        match job.group {
            Group::Mme if wd == mme_context(CMD_COMMIT) => Ok(()),
            Group::Tpc
                if (0x100..0x100 + job.group.engines()).contains(&wd[15])
                    && wd[16..] == [32 << 16, 0, 0, 0, 0, 0] =>
            {
                let mut count = 1u32;
                for i in 0..5 {
                    let size = wd[5 + i];
                    let width = wd[10 + i];
                    if width == 0 || width > size {
                        return Err(PacketError::Sync);
                    }
                    count = count
                        .checked_mul(size.div_ceil(width))
                        .ok_or(PacketError::Length)?;
                }
                if count != job.group.engines() {
                    return Err(PacketError::Sync);
                }
                Ok(())
            }
            _ => Err(PacketError::Sync),
        }
    }

    fn plan_split_job(&self, job: &Job, d: u32, s: u32) -> Result<JobPlan> {
        let ranks = job.group.engines() as usize;
        if job.group == Group::Edma {
            if d != 1 || s != 1 || job.completions != Group::Edma.expected_completions() {
                return Err(PacketError::Job);
            }
            job.validate()?;
            let old = job.program_bytes as usize;
            // Reuse the queue issue decoder. It verifies every list byte,
            // leading MON_ARM/FENCE pairs and the single terminal signal.
            // A 24-byte copy slot for each rank must be active on every row.
            let issues = self.edma_issues()?;
            if issues.is_empty()
                || !issues.len().is_multiple_of(ranks)
                || issues.iter().enumerate().any(|(i, v)| {
                    usize::from(v.rank) != i % ranks || v.ordinal as usize != i / ranks
                })
            {
                return Err(PacketError::Sync);
            }
            let body = issues.len() / ranks * 24;
            let split_bytes = old.checked_sub(16 + body).ok_or(PacketError::Length)?;
            if !split_bytes.is_multiple_of(24) {
                return Err(PacketError::Sync);
            }
            let extra = if split_bytes != 0 { 48 } else { 32 };
            let new_prog_bytes = old.checked_add(extra).ok_or(PacketError::Length)?;
            engine::check_program_length(
                u32::try_from(new_prog_bytes).map_err(|_| PacketError::Length)?,
            )?;
            let sample_stride = if split_bytes != 0 { 384 } else { 256 };
            let prog_base = (ranks * sample_stride).next_multiple_of(256);
            let ecb = (prog_base + ranks * new_prog_bytes).next_multiple_of(256);
            let bytes = ecb + (ranks + 1) * 256;
            return Ok(JobPlan {
                bytes,
                ecb,
                split_bytes,
            });
        }

        if job.context.is_none() {
            return Ok(JobPlan::EMPTY);
        }
        if job.per_engine != (job.group == Group::Mme)
            || d != 1
            || s != 1
            || job.completions != job.group.expected_completions()
        {
            return Err(PacketError::Sync);
        }
        job.validate()?;
        let src = job
            .ecb
            .checked_sub(self.storage.address() as u32)
            .ok_or(PacketError::Address)? as usize;
        let canonical = engine::lists(job.program_bytes, Some(job.group), job.per_engine)?;
        let old = self
            .image
            .get(src..src + canonical.len() * 4)
            .ok_or(PacketError::Length)?;
        if !old
            .iter()
            .copied()
            .eq(canonical.into_iter().flat_map(u32::to_le_bytes))
        {
            return Err(PacketError::Sync);
        }
        self.check_context(job)?;
        let lists = if job.per_engine { 2 } else { 1 };
        let n = job.program_bytes as usize;
        let words = read_u32_words(self.trace_bytes(job.program, lists * n)?)?;
        let split_bytes = match job.group {
            Group::Mme => check_mme_entry_gates(&words[..n / 4], &words[n / 4..])?,
            Group::Tpc => check_tpc_entry_fence(&words)?,
            Group::Edma => unreachable!(),
        };
        let sample_stride = if split_bytes != 0 { 384 } else { 256 };
        let pkt_stride = if split_bytes != 0 { 48 } else { 32 };
        let pkt_base = (ranks * sample_stride).next_multiple_of(256);
        let ecb = (pkt_base + ranks * pkt_stride).next_multiple_of(256);

        let mut rebuilt_chunks = 0usize;
        for (i, list) in old[CHUNK..].chunks_exact(CHUNK).enumerate() {
            let desc = descriptor(list)?;
            let rank_range = if job.per_engine {
                i as u32..i as u32 + 1
            } else {
                0..ranks as u32
            };
            let rebuilt = stamp_split_single(desc, 0, split_bytes, rank_range)?;
            let chunks = rebuilt.len() / CHUNK_WORDS;
            if i != 0 && chunks != rebuilt_chunks {
                return Err(PacketError::Length);
            }
            rebuilt_chunks = chunks;
        }
        let bytes = ecb + (d as usize + lists * rebuilt_chunks) * CHUNK;
        Ok(JobPlan {
            bytes,
            ecb,
            split_bytes,
        })
    }

    /// Check the marked work lists and return the scratch pages needed
    /// for per-rank entry timing. This is a host-only check. It requires one
    /// ordinary work descriptor per list, a full TPC grid and at most one
    /// compute eDMA stage with no padded ranks. Virtual waits are rejected.
    pub fn split_queue_trace_pages(&self) -> Result<usize> {
        self.check_dag_admissible()?;
        let mut total = 0usize;
        let mut edma_jobs = 0usize;
        let mut add = |j: &Job, d: u32, s: u32| -> Result<()> {
            if j.group == Group::Edma {
                edma_jobs += 1;
                if edma_jobs > 1 {
                    return Err(PacketError::Sync);
                }
            }
            let plan = self.plan_split_job(j, d, s)?;
            total = total.checked_add(plan.bytes).ok_or(PacketError::Length)?;
            Ok(())
        };
        for item in &self.dispatches {
            if let Dispatch::Single(j, d, s) = item {
                add(j, *d, *s)?;
            } else {
                for (j, d, s) in check_dispatch_admissible(item)? {
                    add(j, *d, *s)?;
                }
            }
        }
        Ok(total.div_ceil(PAGE).max(1))
    }

    /// Build an opt-in split-bracket worker trace image with `t0` (pre-fence),
    /// interior `t1` (post-entry-gate, before work) on every CP4-fenced
    /// dispatch, and `t2` (`EB=1`, post-work) on 128-byte canary-guarded lines.
    pub(crate) fn split_worker_markers(
        &self,
        storage: Span,
    ) -> Result<(Self, Vec<SplitWorkerSlot>)> {
        let pages = self.split_queue_trace_pages()?;
        if !storage.address().is_multiple_of(PAGE as u64)
            || storage.bytes() != (pages * PAGE) as u64
            || storage.bytes() > u64::from(u32::MAX)
            || !core_span(storage.address() as u32, storage.bytes() as u32)
            || (storage.address() as u32) >> 28 != 5
            || storage.overlaps(self.image().0)
        {
            return Err(PacketError::Address);
        }

        let mut dispatches = self.dispatches.clone();
        let mut image = vec![0u8; storage.bytes() as usize];
        let mut slots = Vec::new();
        let mut offset = 0usize;
        let mut copies = 0u32;

        for (dispatch, item) in dispatches.iter_mut().enumerate() {
            let mut mark = |j: &mut Job, d: u32, s: &mut u32| -> Result<()> {
                let plan = self.plan_split_job(j, d, *s)?;
                if plan.bytes == 0 {
                    return Ok(());
                }
                let end = offset.checked_add(plan.bytes).ok_or(PacketError::Length)?;
                let dst = image.get_mut(offset..end).ok_or(PacketError::Length)?;
                self.mark_split_job(j, d, s, storage.address() + offset as u64, dst, &plan)?;

                let stride = plan.sample_stride();
                for rank in 0..j.group.engines() {
                    let base = offset + rank as usize * stride;
                    let (post_fence_offset, end_offset) = if plan.has_split() {
                        (Some(base + 128), base + 256)
                    } else {
                        (None, base + 128)
                    };
                    slots.push(SplitWorkerSlot {
                        dispatch,
                        group: j.group,
                        rank,
                        pre_offset: base,
                        post_fence_offset,
                        end_offset,
                    });
                }
                if j.group == Group::Edma {
                    copies = advance(copies, j.group)?;
                }
                offset = end;
                Ok(())
            };
            match item {
                Dispatch::Single(j, d, s) => mark(j, *d, s)?,
                Dispatch::ExternalSignal(_) | Dispatch::ExternalWait(_) => {
                    return Err(PacketError::Sync);
                }
                Dispatch::Independent(pair) => {
                    for (j, d, s) in pair {
                        mark(j, *d, s)?;
                    }
                }
                Dispatch::Three(triple) => {
                    for (j, d, s) in triple {
                        mark(j, *d, s)?;
                    }
                }
                Dispatch::Fused(pair)
                    if pair
                        .iter()
                        .all(|(j, ..)| j.context.is_none() && j.group != Group::Edma) => {}
                Dispatch::Fused(_)
                | Dispatch::Pipeline(_)
                | Dispatch::Prefixed(_)
                | Dispatch::Forward(_) => return Err(PacketError::Sync),
            }
        }
        if copies != self.edma_workers() {
            return Err(PacketError::Sync);
        }
        Ok((
            Self {
                storage,
                image,
                dispatches,
                windows: self.windows.clone(),
                configuration: self.configuration.clone(),
                counters: self.counters,
                edma_counter: self.edma_counter,
                edma_bank_counter: self.edma_bank_counter,
                edma_retired: self.edma_retired,
                copy_order: self.copy_order.clone(),
                needs_h6: self.needs_h6,
                compact: self.compact.clone(),
                stock_mme_wds: self.stock_mme_wds,
                short_mme_programs: self.short_mme_programs,
                parallel: Default::default(),
                issued_mme_wds: self.issued_mme_wds,
                report: None,
                dispatch_map: Box::default(),
                linear: Default::default(),
                tpc_train_lengths: self.tpc_train_lengths.clone(),
                updates_outputs: self.updates_outputs,
                external_exchanges: self.external_exchanges,
                widest: self.widest,
                compile_bases: None,
                dynamic_active_groups: 0,
                dynamic_bases: None,
                sram_footprint: self.sram_footprint,
            },
            slots,
        ))
    }

    fn mark_split_edma(
        &self,
        job: &mut Job,
        base: u64,
        dst: &mut [u8],
        plan: &JobPlan,
    ) -> Result<()> {
        let ranks = Group::Edma.engines() as usize;
        let old = job.program_bytes as usize;
        let extra = if plan.has_split() { 48 } else { 32 };
        let n = old + extra;
        let lists = engine::ranked_lists(n as u32, None, ranks)?;
        let src_off = job
            .program
            .checked_sub(self.storage.address())
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(PacketError::Address)?;
        let src = self
            .image
            .get(src_off..src_off + old * ranks)
            .ok_or(PacketError::Address)?;

        let stride = plan.sample_stride();
        let prog_base = (ranks * stride).next_multiple_of(256);
        let programs = dst
            .get_mut(prog_base..prog_base + n * ranks)
            .ok_or(PacketError::Length)?;

        for rank in 0..ranks {
            let sample_off = rank * stride;
            let sample_va = base + sample_off as u64;
            let out = &mut programs[rank * n..(rank + 1) * n];
            let input = &src[rank * old..(rank + 1) * old];
            let (work_and_gates, signal) = input.split_at(old - 16);
            let (gates, body) = work_and_gates.split_at(plan.split_bytes);

            chain::write_words(&mut out[..16], &qman_timestamp(sample_va, false)?)?;
            if plan.has_split() {
                out[16..16 + gates.len()].copy_from_slice(gates);
                let t1_pos = 16 + gates.len();
                chain::write_words(
                    &mut out[t1_pos..t1_pos + 16],
                    &qman_timestamp(sample_va + 128, false)?,
                )?;
                let body_pos = t1_pos + 16;
                out[body_pos..body_pos + body.len()].copy_from_slice(body);
                let t2_pos = body_pos + body.len();
                chain::write_words(
                    &mut out[t2_pos..t2_pos + 16],
                    &qman_timestamp(sample_va + 256, true)?,
                )?;
                out[t2_pos + 16..].copy_from_slice(signal);
            } else {
                out[16..16 + body.len()].copy_from_slice(body);
                let t2_pos = 16 + body.len();
                chain::write_words(
                    &mut out[t2_pos..t2_pos + 16],
                    &qman_timestamp(sample_va + 128, true)?,
                )?;
                out[t2_pos + 16..].copy_from_slice(signal);
            }
        }
        for rank in 0..ranks {
            let sample_off = rank * stride;
            write_canary_line(dst, sample_off)?;
            write_canary_line(dst, sample_off + 128)?;
            if plan.has_split() {
                write_canary_line(dst, sample_off + 256)?;
            }
        }
        chain::write_words(dst.get_mut(plan.ecb..).ok_or(PacketError::Length)?, &lists)?;
        job.program = base + prog_base as u64;
        job.program_bytes = n as u32;
        job.ecb = (base + plan.ecb as u64) as u32;
        job.validate()
    }

    fn mark_split_job(
        &self,
        job: &mut Job,
        d: u32,
        s: &mut u32,
        base: u64,
        dst: &mut [u8],
        plan: &JobPlan,
    ) -> Result<()> {
        if job.group == Group::Edma {
            return self.mark_split_edma(job, base, dst, plan);
        }
        let workers = job.group.engines() as usize;
        let stride = plan.sample_stride();
        let pkt_stride = if plan.has_split() { 48 } else { 32 };
        let pkt_base = (workers * stride).next_multiple_of(256);
        if (base + plan.ecb as u64 - 1) >> 32 != job.program >> 32 {
            return Err(PacketError::Address);
        }
        let rel = (base + pkt_base as u64)
            .checked_sub(job.program)
            .ok_or(PacketError::Address)? as u32;

        for rank in 0..workers {
            let sample_off = rank * stride;
            let sample_va = base + sample_off as u64;
            let pkt_off = pkt_base + rank * pkt_stride;
            write_canary_line(dst, sample_off)?;
            write_canary_line(dst, sample_off + 128)?;
            chain::write_words(
                &mut dst[pkt_off..pkt_off + 16],
                &qman_timestamp(sample_va, false)?,
            )?;
            if plan.has_split() {
                write_canary_line(dst, sample_off + 256)?;
                chain::write_words(
                    &mut dst[pkt_off + 16..pkt_off + 32],
                    &qman_timestamp(sample_va + 128, false)?,
                )?;
                chain::write_words(
                    &mut dst[pkt_off + 32..pkt_off + 48],
                    &qman_timestamp(sample_va + 256, true)?,
                )?;
            } else {
                chain::write_words(
                    &mut dst[pkt_off + 16..pkt_off + 32],
                    &qman_timestamp(sample_va + 128, true)?,
                )?;
            }
        }

        let src = job
            .ecb
            .checked_sub(self.storage.address() as u32)
            .ok_or(PacketError::Address)? as usize;
        let dynamic = d as usize * CHUNK;
        let list_stride = *s as usize * CHUNK;
        let lists = if job.per_engine { 2 } else { 1 };
        let old = self
            .image
            .get(src..src + dynamic + lists * list_stride)
            .ok_or(PacketError::Length)?;
        dst.get_mut(plan.ecb..plan.ecb + dynamic)
            .ok_or(PacketError::Length)?
            .copy_from_slice(&old[..dynamic]);
        job.ecb = (base + plan.ecb as u64) as u32;

        let mut next = plan.ecb + dynamic;
        for (i, list) in old[dynamic..].chunks_exact(list_stride).enumerate() {
            let desc = descriptor(list)?;
            let ranks = if job.per_engine {
                i as u32..i as u32 + 1
            } else {
                0..workers as u32
            };
            let rebuilt = stamp_split_single(desc, rel, plan.split_bytes, ranks)?;
            let bytes = rebuilt.len() * 4;
            if i != 0 && bytes != *s as usize * CHUNK {
                return Err(PacketError::Length);
            }
            *s = (bytes / CHUNK) as u32;
            chain::write_words(dst.get_mut(next..).ok_or(PacketError::Length)?, &rebuilt)?;
            next += bytes;
        }
        job.validate()
    }
}
