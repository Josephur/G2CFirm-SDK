// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in per-rank queue boundaries. Only WD lists get markers. Signal
//! and relay lists (including paired relays) keep their original ECBs.
use super::*;
use crate::packets::engine::qman_timestamp;

#[derive(Clone, Copy, Debug)]
pub(crate) struct WorkerSlot {
    pub dispatch: usize,
    pub group: Group,
    pub rank: u32,
    pub offset: usize,
}

fn pages(job: &Job) -> usize {
    match (job.context, job.group) {
        (None, _) => 0,
        (Some(_), Group::Mme) => 1,
        (Some(_), Group::Tpc) => 2,
    }
}

impl Dag {
    pub(crate) fn worker_pages(&self) -> usize {
        self.dispatches
            .iter()
            .map(|d| match d {
                Dispatch::Single(j, ..) => pages(j),
                Dispatch::Fused(pair) | Dispatch::Independent(pair) => {
                    pair.iter().map(|(j, ..)| pages(j)).sum()
                }
            })
            .sum()
    }

    pub(crate) fn worker_markers(&self, storage: Span) -> Result<(Self, Vec<WorkerSlot>)> {
        if !storage.address().is_multiple_of(PAGE as u64)
            || storage.bytes() != (self.worker_pages() * PAGE) as u64
            || !core_span(storage.address() as u32, storage.bytes() as u32)
            || (storage.address() as u32) >> 28 != 5
            || storage.overlaps(self.image().0)
        {
            return Err(PacketError::Address);
        }
        let mut dispatches = self.dispatches.clone();
        let mut image = vec![0; storage.bytes() as usize];
        let mut slots = Vec::new();
        let mut offset = 0;
        for (dispatch, item) in dispatches.iter_mut().enumerate() {
            let mut mark = |j: &mut Job, d: u32, s: &mut u32| -> Result<()> {
                let size = pages(j) * PAGE;
                if size == 0 {
                    return Ok(());
                }
                self.mark_job(
                    j,
                    d,
                    s,
                    storage.address() + offset as u64,
                    &mut image[offset..offset + size],
                )?;
                for rank in 0..j.group.engines() {
                    slots.push(WorkerSlot {
                        dispatch,
                        group: j.group,
                        rank,
                        offset: offset + rank as usize * 256,
                    });
                }
                offset += size;
                Ok(())
            };
            match item {
                Dispatch::Single(j, d, s) => mark(j, *d, s)?,
                Dispatch::Fused(pair) | Dispatch::Independent(pair) => {
                    for (j, d, s) in pair {
                        mark(j, *d, s)?;
                    }
                }
            }
        }
        Ok((
            Self {
                storage,
                image,
                dispatches,
                windows: self.windows.clone(),
                configuration: self.configuration.clone(),
                counters: self.counters,
                needs_h6: self.needs_h6,
                compact: self.compact.clone(),
                stock_mme_wds: self.stock_mme_wds,
                tpc_train_lengths: self.tpc_train_lengths.clone(),
            },
            slots,
        ))
    }

    // Layout: isolated sample pairs, marker programs, then the copied
    // dynamic list and rebuilt static lists. Original recipe bases stay
    // unchanged. The 32-bit recipe offset cannot carry into CQ_PTR_HI.
    fn mark_job(
        &self,
        job: &mut Job,
        d: u32,
        s: &mut u32,
        base: u64,
        dst: &mut [u8],
    ) -> Result<()> {
        if job.per_engine != (job.group == Group::Mme) || *s == 0 || d == 0 {
            return Err(PacketError::Job);
        }
        let workers = job.group.engines() as usize;
        let program = workers * 256;
        let ecb = (program + workers * 32).next_multiple_of(256);
        if (base + ecb as u64 - 1) >> 32 != job.program >> 32 {
            return Err(PacketError::Address);
        }
        let rel = (base + program as u64)
            .checked_sub(job.program)
            .ok_or(PacketError::Address)? as u32;
        for i in 0..workers * 2 {
            let packet = qman_timestamp(base + (i * 128) as u64, i % 2 == 1)?;
            chain::write_words(&mut dst[program + i * 16..], &packet)?;
        }
        let src = job
            .ecb
            .checked_sub(self.storage.address() as u32)
            .ok_or(PacketError::Address)? as usize;
        let dynamic = d as usize * 256;
        let stride = *s as usize * 256;
        let lists = if job.per_engine { 2 } else { 1 };
        let old = self
            .image
            .get(src..src + dynamic + lists * stride)
            .ok_or(PacketError::Length)?;
        dst.get_mut(ecb..ecb + dynamic)
            .ok_or(PacketError::Length)?
            .copy_from_slice(&old[..dynamic]);
        job.ecb = (base + ecb as u64) as u32;
        let mut next = ecb + dynamic;
        for (i, list) in old[dynamic..].chunks_exact(stride).enumerate() {
            // Tier B gaudi2_arc_eng_packets.h eng_arc_cmd_static_desc_v2_t:
            // cpu_index selects one virtual rank in a broadcast list.
            let ranks = if job.per_engine {
                i as u32..i as u32 + 1
            } else {
                0..workers as u32
            };
            let rebuilt = markers::stamp_ranks(list, rel, true, true, ranks)?;
            let bytes = rebuilt.len() * 4;
            if i != 0 && bytes != *s as usize * 256 {
                return Err(PacketError::Length);
            }
            *s = (bytes / 256) as u32;
            chain::write_words(dst.get_mut(next..).ok_or(PacketError::Length)?, &rebuilt)?;
            next += bytes;
        }
        job.validate()
    }
}
