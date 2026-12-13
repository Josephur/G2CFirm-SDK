// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in per-rank queue boundaries. Only WD lists get markers. Signal
//! and relay lists (including paired relays) keep their original ECBs.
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

struct Layout {
    bytes: usize,
    ecb: usize,
    first: usize,
}

impl Dag {
    fn layout(&self, job: &Job, d: u32, s: u32, packed: bool) -> Layout {
        if job.context.is_none() {
            return Layout {
                bytes: 0,
                ecb: 0,
                first: 0,
            };
        }
        let ranks = job.group.engines() as usize;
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
                };
                need.next_multiple_of(PAGE).max(min_bytes)
            }
        };
        Layout { bytes, ecb, first }
    }

    pub(crate) fn worker_pages(&self) -> usize {
        self.worker_layout_pages(false)
    }

    pub(crate) fn worker_layout_pages(&self, packed: bool) -> usize {
        self.dispatches
            .iter()
            .map(|d| match d {
                Dispatch::Single(j, d, s) => self.layout(j, *d, *s, packed).bytes,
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
        if !storage.address().is_multiple_of(PAGE as u64)
            || storage.bytes() != (self.worker_layout_pages(packed) * PAGE) as u64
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
                let layout = self.layout(j, d, *s, packed);
                let size = layout.bytes;
                if size == 0 {
                    return Ok(());
                }
                self.mark_job(
                    j,
                    d,
                    s,
                    storage.address() + offset as u64,
                    &mut image[offset..offset + size],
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
                offset += size;
                Ok(())
            };
            match item {
                Dispatch::Single(j, d, s) => mark(j, *d, s)?,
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
                short_mme_programs: self.short_mme_programs,
                issued_mme_wds: self.issued_mme_wds,
                report: None,
                dispatch_map: Box::default(),
                linear: Default::default(),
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
        Layout { ecb, first, .. }: Layout,
    ) -> Result<()> {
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
