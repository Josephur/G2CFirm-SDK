// SPDX-License-Identifier: MIT OR Apache-2.0
//! Replaying an emitted MME list is part of offline program validation.
//! The optional queue marker parser uses the same decoder for accounting.
use super::super::engine::{CHUNK_WORDS, NOP, SWITCH, YIELD};
use super::{PacketError, Result};

const MME_CONTEXT_BYTES: u32 = 36;
const MME_CONTEXT_SLOTS: usize = 8;

/// Where the bytes in one DCCM context slot came from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ContextSlot {
    /// Never loaded in this list.
    Empty,
    /// A load is queued. The copy may land at any time until a WD retires it.
    Pending(u32),
    /// Loaded from this byte offset of the context image and retired.
    Ready(u32),
}

/// What one MME dynamic list loads and reads, decoded from its words alone.
pub(super) struct MmeContextReplay {
    /// Byte offset in the context image of the context each WD reads.
    pub sources: Vec<u32>,
    pub sched_dmas: u64,
    pub dma_bytes: u64,
    pub reused_wds: u64,
}

/// Replay the context slots of one MME dynamic list. A slot is unreadable
/// from the moment a load is queued until a WD retires that load, which
/// covers every completion time of the copy. Each retiring WD must pop the
/// load that filled the slot it reads. A WD that retires nothing must read a
/// slot with no queued load.
pub(super) fn replay_mme_contexts(words: &[u32]) -> Result<MmeContextReplay> {
    replay_contexts(words, MME_CONTEXT_BYTES)
}

// Both stock compute groups use the same eight-slot dynamic ECB protocol.
// The TPC context stride is 88 bytes, the MME stride is 36 bytes.
pub(super) fn replay_contexts(words: &[u32], stride: u32) -> Result<MmeContextReplay> {
    if words.is_empty() || !words.len().is_multiple_of(CHUNK_WORDS) {
        return Err(PacketError::Length);
    }
    let bytes = u32::try_from(words.len() * 4).map_err(|_| PacketError::Length)?;
    if words[0] != ((bytes << 8) | (1 << 5)) || words.get(1) != Some(&(NOP | SWITCH)) {
        return Err(PacketError::Job);
    }
    let mut slots = [ContextSlot::Empty; MME_CONTEXT_SLOTS];
    // Queued loads in issue order, as (first slot, slot count).
    let mut queued = std::collections::VecDeque::<(usize, usize)>::new();
    let mut replay = MmeContextReplay {
        sources: Vec::new(),
        sched_dmas: 0,
        dma_bytes: 0,
        reused_wds: 0,
    };
    let mut pos = 2usize;
    while pos < words.len() {
        let word = words[pos];
        match word & 0xf {
            1 => {
                // Padding NOP. Only the leading NOP may switch queues.
                if word & !(0x7fff_fe00 | YIELD) != 1 {
                    return Err(PacketError::Job);
                }
                let end = pos + 1 + (word >> 9) as usize;
                if end > words.len() || pos / CHUNK_WORDS != (end - 1) / CHUNK_WORDS {
                    return Err(PacketError::Length);
                }
                if words[pos + 1..end].iter().any(|&v| v != 0) {
                    return Err(PacketError::Job);
                }
                pos = end;
            }
            2 => {
                // WD_FENCE_AND_EXE with yield, dma_completion 0 or 1 and a slot.
                if word & !(0xf | YIELD | (1 << 5) | (7 << 11)) != 0 {
                    return Err(PacketError::Job);
                }
                let slot = ((word >> 11) & 7) as usize;
                if (word >> 5) & 1 == 1 {
                    let (first, count) = queued.pop_front().ok_or(PacketError::Sync)?;
                    if !(first..first + count).contains(&slot) {
                        return Err(PacketError::Sync);
                    }
                    for s in &mut slots[first..first + count] {
                        let ContextSlot::Pending(source) = *s else {
                            return Err(PacketError::Sync);
                        };
                        *s = ContextSlot::Ready(source);
                    }
                } else {
                    replay.reused_wds += 1;
                }
                let ContextSlot::Ready(source) = slots[slot] else {
                    return Err(PacketError::Sync);
                };
                replay.sources.push(source);
                pos += 1;
            }
            3 => {
                // SCHED_DMA is two words within one 256-byte chunk.
                if pos % CHUNK_WORDS == CHUNK_WORDS - 1 || pos + 1 >= words.len() {
                    return Err(PacketError::Length);
                }
                let size = (word >> 8) & 0x3ff;
                let offset = (word >> 18) & 0x3fff;
                let source = words[pos + 1];
                if (word >> 5) & 7 != 2
                    || size == 0
                    || !size.is_multiple_of(stride)
                    || !offset.is_multiple_of(stride)
                    || !source.is_multiple_of(4)
                {
                    return Err(PacketError::Job);
                }
                let first = (offset / stride) as usize;
                let count = (size / stride) as usize;
                if first + count > MME_CONTEXT_SLOTS || queued.len() == MME_CONTEXT_SLOTS {
                    return Err(PacketError::Sync);
                }
                for (k, s) in slots[first..first + count].iter_mut().enumerate() {
                    // Two queued loads into one slot have no defined order.
                    if matches!(*s, ContextSlot::Pending(_)) {
                        return Err(PacketError::Sync);
                    }
                    let k = u32::try_from(k).map_err(|_| PacketError::Length)?;
                    let at = k
                        .checked_mul(stride)
                        .and_then(|d| source.checked_add(d))
                        .ok_or(PacketError::Length)?;
                    *s = ContextSlot::Pending(at);
                }
                queued.push_back((first, count));
                replay.sched_dmas += 1;
                replay.dma_bytes += u64::from(size);
                pos += 2;
            }
            _ => return Err(PacketError::Job),
        }
    }
    if !queued.is_empty() || replay.sources.is_empty() {
        return Err(PacketError::Sync);
    }
    Ok(replay)
}

/// Require that every WD of a compiled list reads exactly its own logical
/// context, word for word, from the packed image.
pub(super) fn check_mme_context_replay(ecb: &[u32], image: &[u32], logical: &[u32]) -> Result<()> {
    const WORDS: usize = MME_CONTEXT_BYTES as usize / 4;
    let replay = replay_mme_contexts(ecb)?;
    if replay.sources.len() * WORDS != logical.len() {
        return Err(PacketError::Length);
    }
    for (source, want) in replay.sources.iter().zip(logical.chunks_exact(WORDS)) {
        let at = *source as usize / 4;
        if image.get(at..at + WORDS) != Some(want) {
            return Err(PacketError::Job);
        }
    }
    Ok(())
}
