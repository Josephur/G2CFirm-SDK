// SPDX-License-Identifier: MIT OR Apache-2.0
//! One independent MME train per barrier. Gaudi 2 ARC engine packet headers
//! (Tier B) and the Stage 5 ECB parser in upstream main.c.
use super::engine::{ALL, CHUNK_WORDS, NOP, SWITCH, YIELD, finish_chunk};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use super::{Ccb, Completion};
use super::{Group, Job, PacketError, Result, core_span, mme_context, mme_program};
use crate::arena::Span;
use g2cf_mme_desc::{CMD_COMMIT, Descriptor, Gemm, PairedReduction};

pub(crate) const MAX_WDS: usize = 64;
/// A complete single-tile pass-through before a publisher-fenced train.
/// The two static programs must come from checked matrix descriptors.
pub(super) struct Lead<'a> {
    pub gates: &'a [Vec<u32>; 2],
    pub descriptors: [[u32; 182]; 2],
}

/// A checked matrix plan whose first tile can be a train descriptor.
pub(crate) trait Activation {
    fn tile_count(&self) -> u32;
    fn descriptor(
        &self,
        tile: u32,
        engine: u32,
        sob: u32,
    ) -> std::result::Result<Descriptor, g2cf_mme_desc::Error>;
}

impl Activation for Gemm {
    fn tile_count(&self) -> u32 {
        self.tile_count()
    }
    fn descriptor(
        &self,
        tile: u32,
        engine: u32,
        sob: u32,
    ) -> std::result::Result<Descriptor, g2cf_mme_desc::Error> {
        self.descriptor(tile, engine, sob)
    }
}

pub(crate) struct Train {
    pub image: Vec<u8>,
    job: Job,
    dynamic_chunks: u32,
    static_chunks: u32,
}

fn seal(list: &mut Vec<u32>) -> u32 {
    if !list.len().is_multiple_of(CHUNK_WORDS) {
        finish_chunk(list);
    }
    list[0] = ((list.len() as u32 * 4) << 8) | (1 << 5);
    (list.len() / CHUNK_WORDS) as u32
}

impl Train {
    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    pub fn new(
        commands: Span,
        plans: &[impl Activation],
        timestamps: Option<Span>,
    ) -> Result<Self> {
        Self::new_fenced(
            commands,
            plans,
            timestamps,
            &[Vec::new(), Vec::new()],
            false,
        )
    }

    /// Encode a homogeneous routed MME train with optional per-engine SM2 wait
    /// gates on slot 0 and optional virtual TPC SOB wait (`VIRTUAL_SOB_INDEX_TPC`)
    /// on WD 0 (`ctxt_id = 0`) while WDs `1..` use the independent fast-path
    /// context (`ctxt_id = 1`).
    pub fn new_fenced(
        commands: Span,
        plans: &[impl Activation],
        timestamps: Option<Span>,
        gates: &[Vec<u32>; 2],
        wait_virt_tpc_sob: bool,
    ) -> Result<Self> {
        Self::routed(commands, plans, timestamps, gates, wait_virt_tpc_sob, None)
    }

    pub(super) fn prefixed(
        commands: Span,
        plans: &[impl Activation],
        gates: &[Vec<u32>; 2],
        lead: &Lead<'_>,
    ) -> Result<Self> {
        // Same half-page budget as an ordinary single-tile program.
        const MAX_GATE_WORDS: usize = (1536 - 736) / 4;
        if lead.gates[0].len() != lead.gates[1].len() || lead.gates[0].len() > MAX_GATE_WORDS {
            return Err(PacketError::Length);
        }
        Self::routed(commands, plans, None, gates, true, Some(lead))
    }

    fn routed(
        commands: Span,
        plans: &[impl Activation],
        timestamps: Option<Span>,
        gates: &[Vec<u32>; 2],
        wait_virt_tpc_sob: bool,
        lead: Option<&Lead<'_>>,
    ) -> Result<Self> {
        let base = commands.address();
        let routed_start = usize::from(lead.is_some());
        let slots = plans
            .len()
            .checked_add(routed_start)
            .ok_or(PacketError::Length)?;
        if plans.is_empty()
            || slots > MAX_WDS
            || !base.is_multiple_of(256)
            || (base as u32) >> 28 != 5
            || plans.iter().any(|p| p.tile_count() != 1)
            || gates[0].len() != gates[1].len()
        {
            return Err(PacketError::Job);
        }
        // DMA both contexts once. Only the first routed WD uses context
        // zero and waits on VIRTUAL_SOB_INDEX_TPC (tpc=32). An optional
        // stock lead and all later routed WDs use the ordinary context.
        // The channel-2 completion is consumed only by the first WD.
        let ctx_bytes = if wait_virt_tpc_sob { 72u32 } else { 36u32 };
        let mut dynamic = vec![0, NOP | SWITCH, 3 | YIELD | (2 << 5) | (ctx_bytes << 8), 0];
        for i in 0..slots {
            let ctxt_id = u32::from(wait_virt_tpc_sob && i != routed_start);
            dynamic.push(2 | YIELD | (u32::from(i == 0) << 5) | (ctxt_id << 11));
        }
        let dynamic_chunks = seal(&mut dynamic);
        let mut programs = Vec::new();
        let mut static_chunks = 0;
        let mut first_size = 0u32;
        for engine in 0..2 {
            let mut list = vec![0];
            if let Some(prefix) = lead {
                let offset = programs.len() as u32 * 4;
                programs.extend_from_slice(&prefix.gates[engine as usize]);
                programs.extend(mme_program(&prefix.descriptors[engine as usize])?);
                first_size = programs.len() as u32 * 4 - offset;
                super::engine::check_program_length(first_size)?;
                list.extend([
                    5 | YIELD | (ALL << 8) | (first_size << 16) | (1 << 29),
                    offset,
                ]);
            }
            let first = plans[0]
                .descriptor(0, engine as u32, 0)
                .map_err(|_| PacketError::Job)?;
            let mut prev = *first.words();
            for (i, plan) in plans.iter().enumerate() {
                if list.len() % CHUNK_WORDS == CHUNK_WORDS - 1 {
                    finish_chunk(&mut list);
                }
                let offset = programs.len() as u32 * 4;
                if let Some(dst) = timestamps.filter(|_| i == 0 || i + 1 == plans.len()) {
                    // Tier B gaudi2_packets.h packet_msg_long, op=1 (timestamp).
                    // Isolate each engine and endpoint on its own cache line.
                    let addr = dst
                        .subspan((engine * 2 + u64::from(i != 0)) * 128, 128)
                        .map_err(|_| PacketError::Address)?
                        .address();
                    programs.extend([0, 0x8310_0000, addr as u32, (addr >> 32) as u32]);
                }
                if i == 0 {
                    programs.extend_from_slice(&gates[engine as usize]);
                    programs.extend(mme_program(&prev)?);
                } else {
                    let desc = plan
                        .descriptor(0, engine as u32, 0)
                        .map_err(|_| PacketError::Job)?;
                    if Self::routed_update(&mut programs, &prev, desc.words())? {
                        prev = *desc.words();
                    }
                }
                let size = programs.len() as u32 * 4 - offset;
                super::engine::check_program_length(size)?;
                if i == 0 && lead.is_none() {
                    first_size = size;
                }
                list.extend([5 | YIELD | (ALL << 8) | (size << 16) | (1 << 29), offset]);
            }
            list.push(NOP | SWITCH);
            static_chunks = seal(&mut list);
            dynamic.extend(list);
        }
        let context = base + programs.len() as u64 * 4;
        if wait_virt_tpc_sob {
            // Tier B gaudi2_arc_eng_packets.h, virt_sob_ids_t and mme_wd_ctxt_t:
            // bit 24 selects VIRTUAL_SOB_INDEX_TPC; virt_sob_ids.tpc = 32 (sob 0, thr 32).
            let mut gated = mme_context(CMD_COMMIT);
            gated[1] |= 1 << 24;
            gated[2] = 1 << 5;
            programs.extend(gated);
        }
        programs.extend(mme_context(CMD_COMMIT));
        Self::finish(
            commands,
            programs,
            context,
            dynamic,
            [dynamic_chunks, static_chunks],
            first_size,
        )
    }

    /// Emit the shortest valid QMAN update from `prev` to `current` inside a
    /// routed Compact train. Mode 3 overwrites `BASE_ADDR_B` (`[6..8]`), A/C
    /// `validElements[1]`, and `FP8_BIAS` on every active slot, so slots sharing
    /// the same tile geometry update only `COUT0` and `A` (`[2..6]`) via a
    /// 6-word `WREG_BULK`. When a narrower final column tile changes geometry
    /// registers (`[0..2]` or `[8..]`), emit a full `mme_program` and return
    /// `Ok(true)` so subsequent slots in that tile diff against it. This
    /// encoding is never used for a passthrough WD.
    pub(super) fn routed_update(
        programs: &mut Vec<u32>,
        prev: &[u32; 182],
        current: &[u32; 182],
    ) -> Result<bool> {
        if current[..2] == prev[..2] && current[8..] == prev[8..] {
            // WREG_BULK at 0xb010, two qwords, MB and SWTC.
            programs.extend([2, 0xc2b0_1000]);
            programs.extend_from_slice(&current[2..6]);
            return Ok(false);
        }
        programs.extend(mme_program(current)?);
        Ok(true)
    }

    /// Two full register writes on each engine. No opportunity for another
    /// node, signal list or barrier to intervene while accumulators are live.
    #[cfg(test)]
    pub(super) fn reduction(
        commands: Span,
        plan: PairedReduction,
        gates: &[Vec<u32>; 2],
    ) -> Result<Self> {
        Self::reduction_with_bases(commands, plan, gates, None).map(|(t, _)| t)
    }

    pub(super) fn reduction_with_bases(
        commands: Span,
        plan: PairedReduction,
        gates: &[Vec<u32>; 2],
        bases: Option<&super::dag::DynamicBaseLayout>,
    ) -> Result<(Self, bool)> {
        let base = commands.address();
        if !base.is_multiple_of(256) || (base as u32) >> 28 != 5 || gates[0].len() != gates[1].len()
        {
            return Err(PacketError::Job);
        }
        // One DMA loads both 36-byte contexts. Wait for the DMA only on
        // WD 0, then select context 1 on WD 1. Both hand off to static.
        let mut dynamic = vec![
            0,
            NOP | SWITCH,
            3 | YIELD | (2 << 5) | (72 << 8),
            0,
            2 | YIELD | (1 << 5),
            2 | YIELD | (1 << 11),
        ];
        let dynamic_chunks = seal(&mut dynamic);
        let mut programs = Vec::new();
        let mut first_size = 0;
        let mut used_dynamic = false;
        for (engine, gate) in gates.iter().enumerate() {
            let mut list = vec![0];
            let pair = plan
                .descriptors(engine as u32)
                .map_err(|_| PacketError::Job)?;
            for (i, desc) in pair.iter().enumerate() {
                let offset = programs.len() as u32 * 4;
                if i == 0 {
                    programs.extend_from_slice(gate);
                }
                let (encoded, used) = super::engine::mme_program_with_bases(desc.words(), bases)?;
                used_dynamic |= used;
                programs.extend(encoded);
                let size = programs.len() as u32 * 4 - offset;
                super::engine::check_program_length(size)?;
                if i == 0 {
                    if engine != 0 && first_size != size {
                        return Err(PacketError::Length);
                    }
                    first_size = size;
                }
                list.extend([5 | YIELD | (ALL << 8) | (size << 16) | (1 << 29), offset]);
            }
            list.push(NOP | SWITCH);
            seal(&mut list);
            dynamic.extend(list);
        }
        let context = base + programs.len() as u64 * 4;
        let mut partial = mme_context(CMD_COMMIT);
        partial[1] = 1; // SWTC, zero virtual signal increment
        programs.extend(partial);
        programs.extend(mme_context(CMD_COMMIT));
        Ok((
            Self::finish(
                commands,
                programs,
                context,
                dynamic,
                [dynamic_chunks, 1],
                first_size,
            )?,
            used_dynamic,
        ))
    }

    fn finish(
        commands: Span,
        mut programs: Vec<u32>,
        context: u64,
        dynamic: Vec<u32>,
        [dynamic_chunks, static_chunks]: [u32; 2],
        first_size: u32,
    ) -> Result<Self> {
        let base = commands.address();
        programs.resize(programs.len().next_multiple_of(CHUNK_WORDS), 0);
        let ecb = base as u32 + programs.len() as u32 * 4;
        programs.extend(dynamic);
        let len = programs.len() as u32 * 4;
        if commands.bytes() < u64::from(len) {
            return Err(PacketError::CommandSpace);
        }
        if !core_span(base as u32, len) {
            return Err(PacketError::Address);
        }
        let job = Job {
            group: Group::Mme,
            program: base,
            program_bytes: first_size,
            context: Some(context),
            ecb,
            per_engine: true,
            completions: Group::Mme.expected_completions(),
        };
        job.validate()?;
        Ok(Self {
            image: programs.into_iter().flat_map(u32::to_le_bytes).collect(),
            job,
            dynamic_chunks,
            static_chunks,
        })
    }

    /// Exact number of 4 KiB pages required by [`Self::new_fenced`] for the
    /// given slot count and per-engine gate word count (without timestamps).
    #[cfg(test)]
    pub(crate) fn pages(slots: usize, gate_words: usize, wait_virt_tpc_sob: bool) -> Result<usize> {
        Self::pages_for(slots, 1, gate_words, wait_virt_tpc_sob)
    }

    /// Exact number of 4 KiB pages required by [`Self::new_fenced`] when
    /// `full_reloads` slots emit full 736-byte descriptor reloads (`1` for
    /// uniform tiles, `2` when a narrower final column tile reloads geometry)
    /// and the remaining slots emit 24-byte `COUT0`/`A` updates.
    pub(crate) fn pages_for(
        slots: usize,
        full_reloads: usize,
        gate_words: usize,
        wait_virt_tpc_sob: bool,
    ) -> Result<usize> {
        if !(1..=MAX_WDS).contains(&slots) || !(1..=slots).contains(&full_reloads) {
            return Err(PacketError::Job);
        }
        let slot0_bytes = u32::try_from(gate_words)
            .ok()
            .and_then(|w| w.checked_mul(4))
            .and_then(|b| b.checked_add(736))
            .ok_or(PacketError::Length)?;
        super::engine::check_program_length(slot0_bytes)?;
        let per_engine_words = gate_words
            .checked_add(full_reloads.checked_mul(184).ok_or(PacketError::Length)?)
            .and_then(|w| w.checked_add((slots - full_reloads) * 6))
            .ok_or(PacketError::Length)?;
        let ctx_words = if wait_virt_tpc_sob { 18 } else { 9 };
        let prog_ctx_words = per_engine_words
            .checked_mul(2)
            .and_then(|w| w.checked_add(ctx_words))
            .ok_or(PacketError::Length)?
            .next_multiple_of(CHUNK_WORDS);
        let dyn_chunks = (4 + slots).div_ceil(CHUNK_WORDS);
        let mut st_words = 1usize;
        for _ in 0..slots {
            if st_words % CHUNK_WORDS == CHUNK_WORDS - 1 {
                st_words += 1;
            }
            st_words += 2;
        }
        st_words += 1; // NOP | SWITCH
        let st_chunks = st_words.div_ceil(CHUNK_WORDS);
        let total_words = prog_ctx_words
            .checked_add((dyn_chunks + 2 * st_chunks) * CHUNK_WORDS)
            .ok_or(PacketError::Length)?;
        let total_bytes = total_words.checked_mul(4).ok_or(PacketError::Length)?;
        Ok(total_bytes.div_ceil(4096))
    }

    pub(crate) fn dispatch(&self) -> (Job, u32, u32) {
        (self.job, self.dynamic_chunks, self.static_chunks)
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub fn enqueue(
        &self,
        ccb: &mut Ccb,
        stream: u32,
        cg: Completion,
        completions: u32,
    ) -> Result<()> {
        if completions != self.job.completions || cg.force_order_inc != 1 {
            return Err(PacketError::Completion);
        }
        ccb.compute_lists_dispatch(stream, cg, &[self.dispatch()])
    }
}

// Full stock descriptors can share a fenced list only after DAG
// validation has established a common gate and independent destinations.
// The dynamic list uses the same single-context schedule as an ordinary
// Compact train, with a full register program for every activation.
impl Train {
    // Paired and sibling lists keep their original width bound. Wide-pairs
    // matrix runs use one static chunk (31 WDs); long runs extend the same
    // full-descriptor encoder up to MAX_WDS (64) across multiple ECB chunks.
    pub(super) const STOCK_LIMIT: usize = 8;
    pub(super) const RUN_LIMIT: usize = (CHUNK_WORDS - 2) / 2;

    pub(crate) fn stock_pages(wds: usize, gate_words: usize) -> Result<usize> {
        if !(2..=MAX_WDS).contains(&wds) || gate_words > 384 {
            return Err(PacketError::Length);
        }
        let first_size = 736u32 + (4 * gate_words) as u32;
        super::engine::check_program_length(first_size)?;
        let dyn_chunks = (4 + wds).div_ceil(CHUNK_WORDS);
        let mut st_words = 1usize;
        for _ in 0..wds {
            if st_words % CHUNK_WORDS == CHUNK_WORDS - 1 {
                st_words += 1;
            }
            st_words += 2;
        }
        st_words += 1; // NOP | SWITCH
        let st_chunks = st_words.div_ceil(CHUNK_WORDS);
        let bytes = (2 * (wds * 736 + 4 * gate_words) + 36).next_multiple_of(256)
            + (dyn_chunks + 2 * st_chunks) * 256;
        Ok(bytes.div_ceil(4096))
    }

    pub(crate) fn stock(
        commands: Span,
        wds: usize,
        gates: &[Vec<u32>; 2],
        descriptor: impl FnMut(usize, u32) -> Result<[u32; 182]>,
    ) -> Result<Self> {
        Self::stock_list(commands, wds, gates, descriptor, false, None).map(|(t, _)| t)
    }

    /// Checked shorter static program encoder for ordinary stock multi-WD MME
    /// lists (`2..=64` WDs). Preserves the exact dynamic ECB, `mme_context`,
    /// static chunk boundaries, gate prefixes, and full 736-byte WD 0
    /// descriptor per engine (no cross-list carry), emitting minimal verified
    /// QMAN deltas ([`mme_program_after`]) for WDs `1..wds` on each engine.
    #[cfg(test)]
    pub(super) fn stock_short(
        commands: Span,
        wds: usize,
        gates: &[Vec<u32>; 2],
        descriptor: impl FnMut(usize, u32) -> Result<[u32; 182]>,
    ) -> Result<Self> {
        Self::stock_list(commands, wds, gates, descriptor, true, None).map(|(t, _)| t)
    }

    pub(super) fn stock_with_bases(
        commands: Span,
        wds: usize,
        gates: &[Vec<u32>; 2],
        descriptor: impl FnMut(usize, u32) -> Result<[u32; 182]>,
        short: bool,
        bases: Option<&super::dag::DynamicBaseLayout>,
    ) -> Result<(Self, bool)> {
        Self::stock_list(commands, wds, gates, descriptor, short, bases)
    }

    fn stock_list(
        commands: Span,
        wds: usize,
        gates: &[Vec<u32>; 2],
        mut descriptor: impl FnMut(usize, u32) -> Result<[u32; 182]>,
        short: bool,
        bases: Option<&super::dag::DynamicBaseLayout>,
    ) -> Result<(Self, bool)> {
        let max_pages = Self::stock_pages(wds, gates[0].len())?;
        let flexible = short || bases.is_some();
        let base = commands.address();
        if !base.is_multiple_of(4096)
            || (base as u32) >> 28 != 5
            || gates[0].len() != gates[1].len()
            || (!flexible && commands.bytes() != (max_pages * 4096) as u64)
        {
            return Err(PacketError::Job);
        }
        let mut dynamic = vec![0, NOP | SWITCH, 3 | YIELD | (2 << 5) | (36 << 8), 0];
        for i in 0..wds {
            dynamic.push(2 | YIELD | (u32::from(i == 0) << 5));
        }
        let dynamic_chunks = seal(&mut dynamic);
        let mut programs = Vec::new();
        let mut static_chunks = 0;
        let mut first_size = 0u32;
        let mut used_dynamic = false;
        for (engine, gate) in gates.iter().enumerate() {
            let mut list = vec![0];
            let mut prev: Option<[u32; 182]> = None;
            for i in 0..wds {
                if list.len() % CHUNK_WORDS == CHUNK_WORDS - 1 {
                    finish_chunk(&mut list);
                }
                let offset = (4 * programs.len()) as u32;
                let desc = descriptor(i, engine as u32)?;
                if i == 0 {
                    programs.extend_from_slice(gate);
                    if short {
                        super::engine::validate_stock_mme_descriptor(&desc)?;
                    }
                }
                let (encoded, used) = if let Some(previous) = &prev {
                    super::engine::mme_program_after_with_bases(previous, &desc, bases)?
                } else {
                    super::engine::mme_program_with_bases(&desc, bases)?
                };
                used_dynamic |= used;
                programs.extend(encoded);
                if short {
                    prev = Some(desc);
                }
                let size = (4 * programs.len()) as u32 - offset;
                super::engine::check_program_length(size)?;
                if i == 0 {
                    if engine != 0 && first_size != size {
                        return Err(PacketError::Length);
                    }
                    first_size = size;
                }
                list.extend([5 | YIELD | (ALL << 8) | (size << 16) | (1 << 29), offset]);
            }
            list.push(NOP | SWITCH);
            let chunks = seal(&mut list);
            if engine != 0 && chunks != static_chunks {
                return Err(PacketError::Length);
            }
            static_chunks = chunks;
            dynamic.extend(list);
        }
        let context = base + 4 * programs.len() as u64;
        programs.extend(mme_context(CMD_COMMIT));
        if flexible {
            let padded_prog_words = programs.len().next_multiple_of(CHUNK_WORDS);
            let total_bytes = (padded_prog_words + dynamic.len()) * 4;
            let pages = total_bytes.div_ceil(4096);
            if short && bases.is_none() && pages > max_pages {
                return Err(PacketError::Length);
            }
            let page_bytes = u32::try_from(pages * 4096).map_err(|_| PacketError::Length)?;
            if commands.bytes() < u64::from(page_bytes) {
                return Err(PacketError::CommandSpace);
            }
            if !core_span(base as u32, page_bytes) {
                return Err(PacketError::Address);
            }
        }
        Ok((
            Self::finish(
                commands,
                programs,
                context,
                dynamic,
                [dynamic_chunks, static_chunks],
                first_size,
            )?,
            used_dynamic,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::Arena;
    use g2cf_mme_desc::Input;

    #[test]
    fn all_train_lengths_keep_commands_inside_chunks() {
        let commands = Arena::hbm(0x1001_6000_5000_0000, 8192).unwrap().backing();
        let a = 0x1001_6000_8000_0000;
        let plans = (0..MAX_WDS as u64)
            .map(|i| {
                Gemm::new(
                    8,
                    Input::Bf16,
                    a + i * 32768,
                    a + 0x1000000,
                    a + 0x2000000 + i * 16384,
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        assert!(Train::new(commands, &plans[..0], None).is_err());
        for n in 1..=MAX_WDS {
            let train = Train::new(commands, &plans[..n], None).unwrap();
            let words = train
                .image
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect::<Vec<_>>();
            let start = ((train.job.ecb - commands.address() as u32) / 4) as usize;
            let dynamic = &words[start..];
            assert_eq!(dynamic[0] >> 8, train.dynamic_chunks * 256);
            assert_eq!(dynamic[4], 2 | YIELD | 32);
            assert!(dynamic[5..4 + n].iter().all(|&wd| wd == 2 | YIELD));
            let mut list = &dynamic[train.dynamic_chunks as usize * CHUNK_WORDS..];
            let mut offset = 0;
            for _ in 0..2 {
                let len = train.static_chunks as usize * CHUNK_WORDS;
                assert_eq!(list[0] >> 8, len as u32 * 4);
                let mut pos = 1;
                for i in 0..n {
                    if pos % 64 == 63 {
                        assert_eq!(list[pos], NOP);
                        pos += 1;
                    }
                    let size = if i == 0 { 736 } else { 24 };
                    assert_eq!((list[pos] >> 16) & 0x1fff, size);
                    assert_eq!(list[pos + 1], offset);
                    offset += size;
                    pos += 2;
                }
                assert_eq!(list[pos], NOP | SWITCH);
                list = &list[len..];
            }
            assert!(list.is_empty());
            assert_eq!(
                train.job.context,
                Some(commands.address() + u64::from(offset))
            );
        }
    }

    #[test]
    fn compact_train_512x2048_and_virtual_tpc_wait_contexts() {
        let commands = Arena::hbm(0x1001_6000_5000_0000, 16384).unwrap().backing();
        let a = 0x1001_6000_8000_0000;
        for (k, n, input) in [
            (2048u32, 1024u32, Input::Bf16),
            (512, 2048, Input::Bf16),
            (
                2048,
                1024,
                Input::Fp8_143 {
                    bias_a: 7,
                    bias_b: 7,
                },
            ),
            (
                512,
                2048,
                Input::Fp8_143 {
                    bias_a: 7,
                    bias_b: 7,
                },
            ),
        ] {
            let width = u64::from(input.bytes());
            let rows = 8u32;
            let plans = (0..MAX_WDS as u64)
                .map(|i| {
                    Gemm::contiguous(
                        rows,
                        k,
                        n,
                        input,
                        a + i * u64::from(rows * k) * width,
                        a + 0x0400_0000,
                        a + 0x0800_0000 + i * u64::from(rows * n) * 2,
                    )
                    .unwrap()
                })
                .collect::<Vec<_>>();
            let gates = [vec![1u32; 6], vec![2u32; 6]];
            let train = Train::new_fenced(commands, &plans, None, &gates, true).unwrap();
            assert_eq!(
                Train::pages(plans.len(), gates[0].len(), true).unwrap(),
                train.image.len().div_ceil(4096)
            );
            let words: Vec<u32> = train
                .image
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect();
            let ctx_off = ((train.job.context.unwrap() - commands.address()) / 4) as usize;
            // Context 0 waits on VIRTUAL_SOB_INDEX_TPC (bit 24) with threshold 32.
            assert_eq!(words[ctx_off], CMD_COMMIT);
            assert_eq!(words[ctx_off + 1], 0x101 | (1 << 24));
            assert_eq!(words[ctx_off + 2], 32);
            // Context 1 is the independent compact fast-path context.
            assert_eq!(words[ctx_off + 9], CMD_COMMIT);
            assert_eq!(words[ctx_off + 10], 0x101);
            assert_eq!(words[ctx_off + 11], 0);
            // Dynamic ECB: 72-byte SCHED_DMA, WD 0 uses ctxt 0 + dma_comp=1, WDs 1..64 use ctxt 1.
            let ecb_off = ((train.job.ecb - commands.address() as u32) / 4) as usize;
            assert_eq!(words[ecb_off + 2], 3 | YIELD | (2 << 5) | (72 << 8));
            assert_eq!(words[ecb_off + 4], 2 | YIELD | (1 << 5));
            assert!(
                words[ecb_off + 5..ecb_off + 4 + MAX_WDS]
                    .iter()
                    .all(|&w| w == (2 | YIELD | (1 << 11)))
            );
        }
    }
}
