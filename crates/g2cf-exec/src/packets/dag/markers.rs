// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sequence markers live outside the original command images. Only the ECB
//! pointers of the first and last jobs change. Recipe bases still point to
//! the original programs, contexts and Compact run tables.
use super::super::engine::{ALL, CHUNK_WORDS, NOP, SWITCH, YIELD, finish_chunk, qman_timestamp};
use super::*;

const CHUNK: usize = CHUNK_WORDS * 4;

impl Dag {
    pub(crate) fn independent_endpoints(&self) -> [bool; 2] {
        [self.dispatches.first(), self.dispatches.last()]
            .map(|d| matches!(d, Some(Dispatch::Independent(_))))
    }

    pub(crate) fn marked(&self, page: Span) -> Result<Self> {
        let base = page.address();
        if page.bytes() != PAGE as u64
            || !base.is_multiple_of(PAGE as u64)
            || (base as u32) >> 28 != 5
            || page.overlaps(self.image().0)
        {
            return Err(PacketError::Address);
        }
        let mut image = vec![0; PAGE];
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
                // Neither independent list is ordered before the other.
                Dispatch::Independent(pair) => {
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
            needs_h6: self.needs_h6,
            compact: self.compact.clone(),
            stock_mme_wds: self.stock_mme_wds,
            tpc_train_lengths: self.tpc_train_lengths.clone(),
        })
    }
}

// Only consume the checked encoder's STATIC_DESC_V2 and padding NOPs.
// Repack across 256-byte fetch boundaries. Both MME lists use the same
// stride, but only rank zero executes each marker (cpu_index = 0).
fn static_markers(old: &[u8], rel: u32, start: bool, end: bool) -> Result<Vec<u32>> {
    stamp_ranks(old, rel, start, end, 0..1)
}

pub(super) fn stamp_ranks(
    old: &[u8],
    rel: u32,
    start: bool,
    end: bool,
    ranks: std::ops::Range<u32>,
) -> Result<Vec<u32>> {
    if old.is_empty() || !old.len().is_multiple_of(CHUNK) {
        return Err(PacketError::Length);
    }
    let mut words = old
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()));
    if words.next() != Some(((old.len() as u32) << 8) | (1 << 5)) {
        return Err(PacketError::Job);
    }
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
