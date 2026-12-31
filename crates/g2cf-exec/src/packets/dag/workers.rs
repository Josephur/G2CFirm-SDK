// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in per-rank queue boundaries for WD lists and static compute eDMA
//! copies. Standalone signals and relays keep their original ECBs.
use super::*;
use crate::packets::engine::qman_timestamp;

impl Ccb {
    // A replay gets its own sealed buffer, still requiring a separate
    // drain. Only the immutable marker plan retains the original.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn copy_for_worker_trace(&self) -> Self {
        assert!(self.requires_drain);
        Self {
            words: self.words.clone(),
            start: self.start,
            quantum: self.quantum,
            requires_drain: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct WorkerSlot {
    pub dispatch: usize,
    pub group: Group,
    pub rank: u32,
    pub offset: usize,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl WorkerSlot {
    pub(crate) fn valid_rank(self) -> bool {
        self.rank < self.group.engines()
    }
}

struct Layout {
    bytes: usize,
    ecb: usize,
    first: usize,
}

impl Dag {
    fn layout(&self, job: &Job, d: u32, s: u32, packed: bool) -> Layout {
        let ranks = job.group.engines() as usize;
        if job.group == Group::Edma {
            // Per-rank samples, then copies of the static programs with
            // two MSG_LONGs inserted, then the original number of lists.
            let ecb = (ranks * (256 + job.program_bytes as usize + 32)).next_multiple_of(256);
            let need = ecb + (ranks + 1) * 256;
            return Layout {
                bytes: if packed {
                    need
                } else {
                    need.next_multiple_of(PAGE)
                },
                ecb,
                first: 0,
            };
        }
        if job.context.is_none() {
            return Layout {
                bytes: 0,
                ecb: 0,
                first: 0,
            };
        }
        let pack = packed && d == 1 && s == 1;
        // A single static chunk has at most 31 descriptors. Adding two per
        // virtual rank fits in two chunks per MME list or three for the TPC
        // broadcast. Copy the first MME program only if the combined image
        // still fits one page, including both full two-chunk static lists.
        let first = if pack && job.group == Group::Mme && job.program_bytes <= 1024 {
            job.program_bytes as usize + 16
        } else {
            0
        };
        let ecb = (ranks * (256 + 32 + first)).next_multiple_of(256);
        let bytes = if pack {
            let (lists, chunks, markers) = match job.group {
                Group::Mme => (2, 1, if first == 0 { 2 } else { 1 }),
                Group::Tpc => (1, 2, 2 * ranks),
                Group::Edma => unreachable!("static-only eDMA"),
            };
            // The encoder emits up to 31 descriptors per 256 B chunk.
            // Count through the final switch in each original static
            // list. The rebuild below still validates the full grammar.
            let capacity = 31 * chunks - markers;
            let short = job
                .ecb
                .checked_sub(self.storage.address() as u32)
                .and_then(|offset| {
                    let start = offset as usize + 256;
                    self.image.get(start..start + lists * 256)
                })
                .is_some_and(|old| {
                    old.chunks_exact(256).all(|list| {
                        list[4..]
                            .chunks(8)
                            .take(capacity + 1)
                            .any(|v| v[..4] == (engine::NOP | engine::SWITCH).to_le_bytes())
                    })
                });
            ecb + 256 + lists * (chunks + usize::from(!short)) * 256
        } else {
            let lists = if job.per_engine { 2 } else { 1 };
            let rank_range = if job.per_engine {
                0..1
            } else {
                0..ranks as u32
            };
            let rebuilt_chunks = job
                .ecb
                .checked_sub(self.storage.address() as u32)
                .and_then(|offset| {
                    let dynamic = d as usize * 256;
                    let stride = s as usize * 256;
                    let start = offset as usize + dynamic;
                    self.image.get(start..start + stride)
                })
                .and_then(|first_list| {
                    markers::stamp_ranks(first_list, 0, true, true, rank_range).ok()
                })
                .map_or(s as usize + if job.per_engine { 1 } else { 2 }, |v| {
                    v.len() / engine::CHUNK_WORDS
                });
            let need = ecb + (d as usize + lists * rebuilt_chunks) * 256;
            if packed {
                need
            } else {
                let min_bytes = match job.group {
                    Group::Mme => PAGE,
                    Group::Tpc => 2 * PAGE,
                    Group::Edma => unreachable!("static-only eDMA"),
                };
                need.next_multiple_of(PAGE).max(min_bytes)
            }
        };
        Layout { bytes, ecb, first }
    }

    pub(crate) fn worker_pages(&self) -> usize {
        self.worker_layout_pages(false)
    }

    // The original dispatch is authoritative even when *all* samples for
    // a group are absent from a capture of an independent pair or triple.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn worker_ranks(&self, dispatch: usize) -> Option<[u32; 3]> {
        let mut ranks = [0; 3];
        let mut add = |job: &Job| {
            if job.context.is_some() || job.group == Group::Edma {
                ranks[job.group as usize] += job.group.engines();
            }
        };
        match self.dispatches.get(dispatch)? {
            Dispatch::Single(j, ..) => add(j),
            Dispatch::ExternalSignal(_) | Dispatch::ExternalWait(_) => {}
            Dispatch::Three(jobs) => jobs.iter().for_each(|(j, ..)| add(j)),
            Dispatch::Fused(jobs)
            | Dispatch::Independent(jobs)
            | Dispatch::Pipeline(jobs)
            | Dispatch::Prefixed(jobs)
            | Dispatch::Forward(jobs) => jobs.iter().for_each(|(j, ..)| add(j)),
        }
        Some(ranks)
    }

    pub(crate) fn worker_layout_pages(&self, packed: bool) -> usize {
        self.dispatches
            .iter()
            .map(|d| match d {
                Dispatch::Single(j, d, s) => self.layout(j, *d, *s, packed).bytes,
                Dispatch::ExternalSignal(_) | Dispatch::ExternalWait(_) => 0,
                Dispatch::Three(triple) => triple
                    .iter()
                    .map(|(j, d, s)| self.layout(j, *d, *s, packed).bytes)
                    .sum(),
                Dispatch::Fused(pair)
                | Dispatch::Independent(pair)
                | Dispatch::Pipeline(pair)
                | Dispatch::Prefixed(pair)
                | Dispatch::Forward(pair) => pair
                    .iter()
                    .map(|(j, d, s)| self.layout(j, *d, *s, packed).bytes)
                    .sum(),
            })
            .sum::<usize>()
            .div_ceil(PAGE)
    }

    pub(crate) fn worker_markers(&self, storage: Span) -> Result<(Self, Vec<WorkerSlot>)> {
        self.worker_layout(storage, false)
    }

    pub(crate) fn worker_layout(
        &self,
        storage: Span,
        packed: bool,
    ) -> Result<(Self, Vec<WorkerSlot>)> {
        // Replays of output updates are not qualified.
        if self.updates_outputs {
            return Err(PacketError::Job);
        }
        if !storage.address().is_multiple_of(PAGE as u64)
            || storage.bytes() != (self.worker_layout_pages(packed) * PAGE) as u64
            || storage.bytes() > u64::from(u32::MAX)
            || !core_span(storage.address() as u32, storage.bytes() as u32)
            || (storage.address() as u32) >> 28 != 5
            || storage.overlaps(self.image().0)
        {
            return Err(PacketError::Address);
        }
        let mut dispatches = self.dispatches.clone();
        let mut image = vec![0; storage.bytes() as usize];
        let mut slots = Vec::new();
        let mut offset = 0usize;
        let mut copies = 0;
        for (dispatch, item) in dispatches.iter_mut().enumerate() {
            let mut mark = |j: &mut Job, d: u32, s: &mut u32| -> Result<()> {
                let layout = self.layout(j, d, *s, packed);
                let size = layout.bytes;
                if size == 0 {
                    return Ok(());
                }
                let end = offset.checked_add(size).ok_or(PacketError::Length)?;
                self.mark_job(
                    j,
                    d,
                    s,
                    storage.address() + offset as u64,
                    image.get_mut(offset..end).ok_or(PacketError::Length)?,
                    layout,
                )?;
                for rank in 0..j.group.engines() {
                    slots.push(WorkerSlot {
                        dispatch,
                        group: j.group,
                        rank,
                        offset: offset + rank as usize * 256,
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
                Dispatch::ExternalSignal(_) | Dispatch::ExternalWait(_) => {}
                Dispatch::Three(triple) => {
                    for (j, d, s) in triple {
                        mark(j, *d, s)?;
                    }
                }
                Dispatch::Fused(pair)
                | Dispatch::Independent(pair)
                | Dispatch::Pipeline(pair)
                | Dispatch::Prefixed(pair)
                | Dispatch::Forward(pair) => {
                    for (j, d, s) in pair {
                        mark(j, *d, s)?;
                    }
                }
            }
        }
        if copies != self.edma_counter {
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

    // Private static LIN_DMA programs have no WD or QMAN switch. Include
    // the arm/fence waits and any inactive NOPs. Timestamp with EB before
    // the original EB SOB signal, so no consumer is released early.
    fn mark_edma(&self, job: &mut Job, base: u64, dst: &mut [u8], ecb: usize) -> Result<()> {
        job.validate()?;
        let ranks = Group::Edma.engines() as usize;
        let old = job.program_bytes as usize;
        if job.completions != Group::Edma.expected_completions()
            || old < 40
            || !((old - 16).is_multiple_of(24) || (old >= 80 && (old - 32).is_multiple_of(24)))
            || (job.program as u32).checked_add((old * ranks).next_multiple_of(256) as u32)
                != Some(job.ecb)
        {
            return Err(PacketError::Job);
        }
        let n = old + 32;
        let lists = engine::ranked_lists(n as u32, None, ranks)?;
        let src = job
            .program
            .checked_sub(self.storage.address())
            .and_then(|off| usize::try_from(off).ok())
            .and_then(|off| self.image.get(off..))
            .ok_or(PacketError::Address)?;
        let old_lists = engine::ranked_lists(job.program_bytes, None, ranks)?;
        let off = (old * ranks).next_multiple_of(256);
        if !src
            .get(off..off + old_lists.len() * 4)
            .is_some_and(|bytes| {
                bytes
                    .chunks_exact(4)
                    .zip(&old_lists)
                    .all(|(a, b)| a == b.to_le_bytes())
            })
        {
            return Err(PacketError::Job);
        }
        let program = ranks * 256;
        let programs = dst
            .get_mut(program..program + n * ranks)
            .ok_or(PacketError::Length)?;
        for (rank, out) in programs.chunks_exact_mut(n).enumerate() {
            let sample = base + (rank * 256) as u64;
            let input = &src[rank * old..(rank + 1) * old];
            let (work, signal) = input.split_at(old - 16);
            // SyncPool::signal, one short SOB credit. Copy the destination
            // unchanged, including the bank selected by the original DAG.
            if signal[..4] != 0x8000_0001u32.to_le_bytes()
                || signal[4..8] != 0xa300_0000u32.to_le_bytes()
            {
                return Err(PacketError::Job);
            }
            chain::write_words(out, &qman_timestamp(sample, false)?)?;
            out[16..old].copy_from_slice(work);
            chain::write_words(&mut out[old..], &qman_timestamp(sample + 128, true)?)?;
            out[old + 16..].copy_from_slice(signal);
        }
        chain::write_words(dst.get_mut(ecb..).ok_or(PacketError::Length)?, &lists)?;
        job.program = base + program as u64;
        job.program_bytes = n as u32;
        job.ecb = (base + ecb as u64) as u32;
        job.validate()
    }

    // WD layout: isolated sample pairs, marker programs, then the copied
    // dynamic list and rebuilt static lists. Original recipe bases stay
    // unchanged. The 32-bit recipe offset cannot carry into CQ_PTR_HI.
    fn mark_job(
        &self,
        job: &mut Job,
        d: u32,
        s: &mut u32,
        base: u64,
        dst: &mut [u8],
        Layout { ecb, first, .. }: Layout,
    ) -> Result<()> {
        if job.group == Group::Edma {
            if d != 1 || *s != 1 {
                return Err(PacketError::Job);
            }
            return self.mark_edma(job, base, dst, ecb);
        }
        if job.per_engine != (job.group == Group::Mme) || *s == 0 || d == 0 {
            return Err(PacketError::Job);
        }
        let workers = job.group.engines() as usize;
        let program = workers * 256;
        if (base + ecb as u64 - 1) >> 32 != job.program >> 32 {
            return Err(PacketError::Address);
        }
        let rel = (base + program as u64)
            .checked_sub(job.program)
            .ok_or(PacketError::Address)? as u32;
        for i in 0..workers * 2 {
            let packet = qman_timestamp(base + (i * 128) as u64, i % 2 == 1)?;
            let pos = if first != 0 && i % 2 == 0 {
                program + workers * 32 + i / 2 * first
            } else {
                program + i * 16
            };
            chain::write_words(&mut dst[pos..], &packet)?;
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
            let mut rebuilt = markers::stamp_ranks(list, rel, first == 0, true, ranks)?;
            if first != 0 {
                // Same prefix as Train::new_fenced with timestamps. Per-rank
                // lists have distinct offsets. Keep the original ALL/YIELD
                // handoff and copy every gate and WREG byte unchanged.
                let desc = 5 | engine::YIELD | (engine::ALL << 8) | (1 << 29);
                if rebuilt[1] != desc | (job.program_bytes << 16) {
                    return Err(PacketError::Job);
                }
                let source = job
                    .program
                    .checked_sub(self.storage.address())
                    .ok_or(PacketError::Address)? as usize
                    + rebuilt[2] as usize;
                let bytes = self
                    .image
                    .get(source..source + first - 16)
                    .ok_or(PacketError::Length)?;
                let offset = workers * 32 + i * first;
                let start = program + offset;
                dst[start + 16..start + first].copy_from_slice(bytes);
                rebuilt[1] = desc | ((first as u32) << 16);
                rebuilt[2] = rel.checked_add(offset as u32).ok_or(PacketError::Address)?;
            }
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
