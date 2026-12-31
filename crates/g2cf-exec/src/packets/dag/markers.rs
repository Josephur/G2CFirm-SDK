// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sequence markers live outside the original command images. Only the ECB
//! pointers of the first and last jobs change. Recipe bases still point to
//! the original programs, contexts and Compact run tables.
use super::super::engine::{ALL, CHUNK_WORDS, NOP, SWITCH, YIELD, finish_chunk, qman_timestamp};
use super::mme_replay::replay_mme_contexts;
use super::*;

const CHUNK: usize = CHUNK_WORDS * 4;

impl Dag {
    pub(crate) fn independent_endpoints(&self) -> [bool; 2] {
        [self.dispatches.first(), self.dispatches.last()].map(|d| {
            matches!(
                d,
                Some(Dispatch::Independent(_) | Dispatch::Pipeline(_) | Dispatch::Prefixed(_))
            )
        })
    }

    pub(crate) fn marker_pages(&self) -> usize {
        let Some(last) = self.dispatches.len().checked_sub(1) else {
            return 1;
        };
        let extra = self.independent_endpoints();
        let markers = if extra.contains(&true) {
            2 * CHUNK
        } else {
            CHUNK
        };
        let mut offset = markers + CHUNK;
        let mut count = |job: Job, dyn_chunks: u32, st_chunks: u32, start: bool, end: bool| {
            let Some(src) = job.ecb.checked_sub(self.storage.address() as u32) else {
                return;
            };
            let dynamic = dyn_chunks as usize * CHUNK;
            let stride = st_chunks as usize * CHUNK;
            let engines = if job.per_engine { 2 } else { 1 };
            let Some(old) = self
                .image
                .get(src as usize..src as usize + dynamic + engines * stride)
            else {
                return;
            };
            let Some(first_list) = old[dynamic..].chunks_exact(stride).next() else {
                return;
            };
            let chunks = static_markers(first_list, 0, start, end)
                .map_or(st_chunks as usize + 1, |v| v.len() / CHUNK_WORDS);
            offset += dynamic + engines * chunks * CHUNK;
        };
        let endpoints: &[usize] = if last == 0 { &[0] } else { &[0, last] };
        for &i in endpoints {
            match self.dispatches[i] {
                Dispatch::Single(job, d, s) => count(job, d, s, i == 0, i == last),
                Dispatch::Fused(pair) if i != last || pair[0].0.group == Group::Mme => {
                    let (job, d, s) = pair[0];
                    count(job, d, s, i == 0, i == last);
                }
                Dispatch::Forward(pair) if i != last => {
                    let (job, d, s) = pair[0];
                    count(job, d, s, i == 0, i == last);
                }
                Dispatch::Independent(pair)
                | Dispatch::Pipeline(pair)
                | Dispatch::Prefixed(pair) => {
                    for (job, d, s) in pair {
                        count(job, d, s, i == 0, i == last);
                    }
                }
                _ => {}
            }
        }
        offset.div_ceil(PAGE).max(1)
    }

    pub(crate) fn marked(&self, page: Span) -> Result<Self> {
        // Endpoint-only instrumentation currently covers MME and TPC.
        // Replays of output updates are not qualified.
        if self.updates_outputs {
            return Err(PacketError::Job);
        }
        if self.edma_counter != 0 || self.edma_bank_counter != 0 {
            return Err(PacketError::Job);
        }
        let bytes = self.marker_pages() * PAGE;
        let base = page.address();
        if page.bytes() != bytes as u64
            || !base.is_multiple_of(PAGE as u64)
            || !core_span(base as u32, bytes as u32)
            || (base as u32) >> 28 != 5
            || page.overlaps(self.image().0)
        {
            return Err(PacketError::Address);
        }
        let mut image = vec![0; bytes];
        let extra = self.independent_endpoints();
        let markers = if extra.contains(&true) {
            2 * CHUNK
        } else {
            CHUNK
        };
        for (i, used) in [true, true, extra[0], extra[1]].into_iter().enumerate() {
            if used {
                let packet = qman_timestamp(base + i as u64 * 128, i % 2 != 0)?;
                chain::write_words(&mut image[markers + i * 16..], &packet)?;
            }
        }
        let mut dispatches = self.dispatches.clone();
        let last = dispatches.len().checked_sub(1).ok_or(PacketError::Empty)?;
        let mut offset = markers + CHUNK;
        for (i, dispatch) in dispatches.iter_mut().enumerate() {
            if i != 0 && i != last {
                continue;
            }
            let mut stamp =
                |job: &mut Job, dyn_chunks: u32, st_chunks: &mut u32, peer: bool| -> Result<()> {
                    let src = job
                        .ecb
                        .checked_sub(self.storage.address() as u32)
                        .ok_or(PacketError::Address)? as usize;
                    let dynamic = dyn_chunks as usize * CHUNK;
                    let stride = *st_chunks as usize * CHUNK;
                    let engines = if job.per_engine { 2 } else { 1 };
                    let old = self
                        .image
                        .get(src..src + dynamic + engines * stride)
                        .ok_or(PacketError::Length)?;
                    job.ecb = (base as u32)
                        .checked_add(offset as u32)
                        .ok_or(PacketError::Address)?;
                    image
                        .get_mut(offset..offset + dynamic)
                        .ok_or(PacketError::Length)?
                        .copy_from_slice(&old[..dynamic]);
                    offset += dynamic;
                    let marker = base + markers as u64 + u64::from(peer) * 32;
                    if (marker + 31) >> 32 != job.program >> 32 {
                        return Err(PacketError::Address);
                    }
                    let rel = marker
                        .checked_sub(job.program)
                        .ok_or(PacketError::Address)? as u32;
                    for (rank, list) in old[dynamic..].chunks_exact(stride).enumerate() {
                        let rebuilt = static_markers(list, rel, i == 0, i == last)?;
                        let chunks = rebuilt.len() / CHUNK_WORDS;
                        if rank != 0 && *st_chunks as usize != chunks {
                            return Err(PacketError::Length);
                        }
                        *st_chunks = chunks as u32;
                        chain::write_words(
                            image.get_mut(offset..).ok_or(PacketError::Length)?,
                            &rebuilt,
                        )?;
                        offset += chunks * CHUNK;
                    }
                    Ok(())
                };
            match dispatch {
                Dispatch::Single(job, d, s) => stamp(job, *d, s, false)?,
                // A chain starts and ends on its MME list. A Compact
                // publication starts on the writer and has a static tail.
                Dispatch::Fused(pair) if i != last || pair[0].0.group == Group::Mme => {
                    let (job, d, s) = &mut pair[0];
                    stamp(job, *d, s, false)?;
                }
                // Forward pairs always have a trailing TPC signal.
                Dispatch::Forward(pair) if i != last => {
                    let (job, d, s) = &mut pair[0];
                    stamp(job, *d, s, false)?;
                }
                // Both lists can start independently. A publication with
                // a stock lead always ends with separate signal lists.
                Dispatch::Independent(pair)
                | Dispatch::Pipeline(pair)
                | Dispatch::Prefixed(pair) => {
                    for (j, (job, d, s)) in pair.iter_mut().enumerate() {
                        stamp(job, *d, s, j != 0)?;
                    }
                }
                _ => return Err(PacketError::Job),
            }
        }
        Ok(Self {
            storage: page,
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
        })
    }
}

// Only consume the checked encoder's STATIC_DESC_V2 and padding NOPs.
// Repack across 256-byte fetch boundaries. Both MME lists use the same
// stride, but only rank zero executes each marker (cpu_index = 0).
fn static_markers(old: &[u8], rel: u32, start: bool, end: bool) -> Result<Vec<u32>> {
    stamp_ranks(old, rel, start, end, 0..1)
}

pub(super) fn walk_static(old: &[u8], mut push: impl FnMut(u32, u32)) -> Result<()> {
    if old.is_empty() || !old.len().is_multiple_of(CHUNK) {
        return Err(PacketError::Length);
    }
    let mut words = old
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()));
    if words.next() != Some(((old.len() as u32) << 8) | (1 << 5)) {
        return Err(PacketError::Job);
    }
    loop {
        let word = words.next().ok_or(PacketError::Length)?;
        if word == NOP | SWITCH {
            break;
        }
        if word & 0x1ff == NOP {
            for _ in 0..word >> 9 {
                if words.next() != Some(0) {
                    return Err(PacketError::Job);
                }
            }
        } else if word & !(YIELD | (0x1fff << 16)) == 5 | (ALL << 8) | (1 << 29) {
            push(word, words.next().ok_or(PacketError::Length)?);
        } else {
            return Err(PacketError::Job);
        }
    }
    let remaining = words.len();
    if remaining >= CHUNK_WORDS
        || (remaining > 0
            && (words.next() != Some(NOP | ((remaining as u32 - 1) << 9)) || words.any(|v| v != 0)))
    {
        return Err(PacketError::Job);
    }
    Ok(())
}

/// Independent accounting of MME dynamic ECB context loads and WDs decoded
/// directly from the compiled command image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MmeContextDmaStats {
    pub wds: u64,
    pub sched_dmas: u64,
    pub dma_bytes: u64,
    pub reused_wds: u64,
    pub dynamic_chunks: u64,
}

fn walk_mme_dynamic(old: &[u8], stats: &mut MmeContextDmaStats) -> Result<()> {
    if old.is_empty() || !old.len().is_multiple_of(CHUNK) {
        return Err(PacketError::Length);
    }
    let words: Vec<u32> = old
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    let replay = replay_mme_contexts(&words)?;
    stats.wds += replay.sources.len() as u64;
    stats.sched_dmas += replay.sched_dmas;
    stats.dma_bytes += replay.dma_bytes;
    stats.reused_wds += replay.reused_wds;
    stats.dynamic_chunks += (old.len() / CHUNK) as u64;
    Ok(())
}

impl Dag {
    // Unmarked lists address the original command arena. A static-only
    // signal or relay has no WD and must not count toward program length.
    pub(crate) fn mme_static_program_bytes(&self) -> Result<[u64; 2]> {
        let mut totals = [0; 2];
        let mut count = |job: &Job, d: u32, s: u32| -> Result<()> {
            if job.context.is_none() || job.group != Group::Mme {
                return Ok(());
            }
            if !job.per_engine || d == 0 || s == 0 {
                return Err(PacketError::Job);
            }
            let offset = job
                .ecb
                .checked_sub(self.storage.address() as u32)
                .ok_or(PacketError::Address)? as usize;
            let start = offset + d as usize * CHUNK;
            let stride = s as usize * CHUNK;
            let lists = self
                .image
                .get(start..start + 2 * stride)
                .ok_or(PacketError::Length)?;
            for (total, list) in totals.iter_mut().zip(lists.chunks_exact(stride)) {
                walk_static(list, |word, _| *total += u64::from((word >> 16) & 0x1fff))?;
            }
            Ok(())
        };
        for entry in &self.dispatches {
            match entry {
                Dispatch::Single(j, d, s) => count(j, *d, *s)?,
                Dispatch::ExternalSignal(j) | Dispatch::ExternalWait(j) => count(j, 1, 1)?,
                Dispatch::Three(triple) => {
                    for (j, d, s) in triple {
                        count(j, *d, *s)?;
                    }
                }
                Dispatch::Fused(pair)
                | Dispatch::Pipeline(pair)
                | Dispatch::Independent(pair)
                | Dispatch::Prefixed(pair)
                | Dispatch::Forward(pair) => {
                    for (j, d, s) in pair {
                        count(j, *d, *s)?;
                    }
                }
            }
        }
        Ok(totals)
    }

    /// Decode every MME dynamic ECB in this unmarked DAG and report total WDs,
    /// `SCHED_DMA` count, context DMA bytes, `dma_comp == 0` reused WDs, and
    /// dynamic ECB chunks. Excludes static-only signals and relays.
    pub(crate) fn mme_context_dma_stats(&self) -> Result<MmeContextDmaStats> {
        let mut stats = MmeContextDmaStats::default();
        let mut count = |job: &Job, d: u32, s: u32| -> Result<()> {
            if job.context.is_none() || job.group != Group::Mme {
                return Ok(());
            }
            if !job.per_engine || d == 0 || s == 0 {
                return Err(PacketError::Job);
            }
            let offset = job
                .ecb
                .checked_sub(self.storage.address() as u32)
                .ok_or(PacketError::Address)? as usize;
            let len = d as usize * CHUNK;
            let dynamic = self
                .image
                .get(offset..offset + len)
                .ok_or(PacketError::Length)?;
            walk_mme_dynamic(dynamic, &mut stats)
        };
        for entry in &self.dispatches {
            match entry {
                Dispatch::Single(j, d, s) => count(j, *d, *s)?,
                Dispatch::ExternalSignal(j) | Dispatch::ExternalWait(j) => count(j, 1, 1)?,
                Dispatch::Three(triple) => {
                    for (j, d, s) in triple {
                        count(j, *d, *s)?;
                    }
                }
                Dispatch::Fused(pair)
                | Dispatch::Pipeline(pair)
                | Dispatch::Independent(pair)
                | Dispatch::Prefixed(pair)
                | Dispatch::Forward(pair) => {
                    for (j, d, s) in pair {
                        count(j, *d, *s)?;
                    }
                }
            }
        }
        Ok(stats)
    }
}

pub(super) fn stamp_ranks(
    old: &[u8],
    rel: u32,
    start: bool,
    end: bool,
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
    if start {
        for rank in ranks.clone() {
            push(
                STAMP | (rank << 8),
                rel.checked_add(rank * 32).ok_or(PacketError::Address)?,
            );
        }
    }
    walk_static(old, &mut push)?;
    if end {
        for rank in ranks {
            push(
                STAMP | (rank << 8),
                rel.checked_add(rank * 32 + 16)
                    .ok_or(PacketError::Address)?,
            );
        }
    }
    out.push(NOP | SWITCH);
    if !out.len().is_multiple_of(CHUNK_WORDS) {
        finish_chunk(&mut out);
    }
    out[0] = ((out.len() as u32 * 4) << 8) | (1 << 5);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn descriptor_boundaries_and_refusal() {
        for count in 1..=64 {
            let mut old = vec![0];
            let desc = 5 | (ALL << 8) | (736 << 16) | (1 << 29) | YIELD;
            for i in 0..count {
                if old.len() % CHUNK_WORDS == CHUNK_WORDS - 1 {
                    finish_chunk(&mut old);
                }
                old.extend([desc, i * 736]);
            }
            old.push(NOP | SWITCH);
            if !old.len().is_multiple_of(CHUNK_WORDS) {
                finish_chunk(&mut old);
            }
            old[0] = ((old.len() as u32 * 4) << 8) | (1 << 5);
            let bytes: Vec<_> = old.iter().flat_map(|v| v.to_le_bytes()).collect();
            let marked = static_markers(&bytes, 4096, true, true).unwrap();
            assert_eq!(
                marked.iter().filter(|&&x| x == desc).count(),
                count as usize
            );
            assert_eq!(marked.len() % CHUNK_WORDS, 0);
            assert_eq!(&marked[1..3], &[0x20100005, 4096]);
            assert!(
                marked
                    .windows(3)
                    .any(|w| w == [0x20100005, 4112, NOP | SWITCH])
            );
            for chunk in marked.chunks_exact(CHUNK_WORDS) {
                assert!(![desc, 0x20100005].contains(&chunk[CHUNK_WORDS - 1]));
            }
        }
        assert!(static_markers(&[0; CHUNK], 0, true, false).is_err());
        let mut bytes = [0; CHUNK];
        chain::write_words(
            &mut bytes,
            &[
                ((CHUNK as u32) << 8) | (1 << 5),
                NOP | SWITCH,
                NOP | (61 << 9),
            ],
        )
        .unwrap();
        bytes[CHUNK - 1] = 1;
        assert!(static_markers(&bytes, 0, true, false).is_err());
        assert_eq!(
            qman_timestamp(0x1001_6001_5000_0100, true).unwrap(),
            [0, 0xa310_0000, 0x5000_0100, 0x1001_6001]
        );
        assert!(qman_timestamp(0x1001_6001_5000_0101, false).is_err());
    }
}
