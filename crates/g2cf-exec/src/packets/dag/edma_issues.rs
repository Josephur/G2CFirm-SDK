// SPDX-License-Identifier: MIT OR Apache-2.0
//! Read the sealed lists on demand, independently of transfer planning.
//! Tier B gaudi2_packets.h and gaudi2_arc_eng_packets.h. Only the stock
//! static compute lists emitted by this crate are recognized.
use super::*;
use edma::RANKS;

/// One expected LIN_DMA packet. Hardware execution and its physical
/// boundaries require separate evidence from a capture provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EdmaIssue {
    /// Zero-based index in the original graph's dispatch map.
    pub dispatch: u32,
    /// Zero-based copy slot within this dispatch, shared by all ranks.
    pub ordinal: u32,
    pub rank: u16,
    pub src: u64,
    pub dst: u64,
    pub bytes: u32,
}

impl EdmaIssue {
    /// Physical compute ranks in the five-list stock dispatch, including
    /// those with only padding and a completion message.
    pub const RANK_COUNT: usize = RANKS;
}

// Tier B sob_objs_regs.h, as in packets::sync. Validate rank zero against
// the SM aperture even if all ranks agree on the same malformed message.
#[derive(Default)]
struct ListSync {
    primary: Option<u64>,
    monitor: Option<u64>,
}

impl ListSync {
    fn check(&mut self, msg: &[u32], signal: bool, bank: u32) -> Result<()> {
        let addr = u64::from(msg[2]) | u64::from(msg[3]) << 32;
        let sm = addr & !0xffff;
        let word = (msg[2] & 0xffff) / 4;
        if addr & 3 != 0
            || self
                .primary
                .or(self.monitor)
                .is_some_and(|a| a & !0xffff != sm)
        {
            return Err(PacketError::Sync);
        }
        if signal {
            SyncPool::new(sm, word, 1, 0, 1)?;
            if *self.primary.get_or_insert(addr) + 4 * u64::from(bank) != addr {
                return Err(PacketError::Sync);
            }
        } else {
            let row = word.checked_sub(0xe000 / 4).ok_or(PacketError::Sync)?;
            SyncPool::new(sm, 0, 1, row, RANKS as u32)?;
            // Nonzero short target, SOP=0 (>=), exactly one unmasked SOB.
            if msg[0] >> 17 == 0
                || msg[0] & (1 << 16) != 0
                || !(!msg[0] & 0xff00).is_power_of_two()
                || *self.monitor.get_or_insert(addr) != addr
            {
                return Err(PacketError::Sync);
            }
        }
        Ok(())
    }
}

impl Dag {
    /// Enumerate active eDMA packets in dispatch, slot, rank order for
    /// [`crate::trace::activity::Expected::edma`]. A pitched list may have
    /// many slots. Skips monitor waits, receipts and triple-NOP padding.
    /// The original immutable host image is used even before submission.
    pub fn edma_issues(&self) -> Result<Vec<EdmaIssue>> {
        if self.dynamic_bases.is_some() {
            return Err(PacketError::Job);
        }
        let mut out = Vec::new();
        let mut sync = ListSync::default();
        let mut workers = 0;
        for (index, d) in self.dispatches.iter().enumerate() {
            let mut seen = false;
            let mut visit = |job: &Job, dynamic, stride| {
                if job.group == Group::Edma {
                    if seen
                        || dynamic != 1
                        || stride != 1
                        || job.completions != Group::Edma.expected_completions()
                    {
                        return Err(PacketError::Job);
                    }
                    seen = true;
                    workers = advance(workers, Group::Edma)?;
                    let dispatch = u32::try_from(index).map_err(|_| PacketError::Length)?;
                    self.read_edma(dispatch, job, &mut sync, &mut out)?;
                }
                Ok(())
            };
            match d {
                Dispatch::Single(job, a, b) => visit(job, *a, *b)?,
                Dispatch::ExternalSignal(_) | Dispatch::ExternalWait(_) => {}
                Dispatch::Three(jobs) => {
                    for (job, a, b) in jobs {
                        visit(job, *a, *b)?;
                    }
                }
                Dispatch::Fused(jobs)
                | Dispatch::Independent(jobs)
                | Dispatch::Pipeline(jobs)
                | Dispatch::Prefixed(jobs)
                | Dispatch::Forward(jobs) => {
                    for (job, a, b) in jobs {
                        visit(job, *a, *b)?;
                    }
                }
            }
        }
        // A second bank occurs only in a single ranked dispatch. Use the
        // underlying counts even when the MME pair retires both receipts.
        if workers != self.edma_workers()
            || self.edma_bank_counter != 0
                && (workers != RANKS as u32 || self.edma_bank_counter != workers)
        {
            return Err(PacketError::Job);
        }
        Ok(out)
    }

    fn read_edma(
        &self,
        dispatch: u32,
        job: &Job,
        sync: &mut ListSync,
        out: &mut Vec<EdmaIssue>,
    ) -> Result<()> {
        job.validate()?;
        let offset = job
            .program
            .checked_sub(self.storage.address())
            .and_then(|n| usize::try_from(n).ok())
            .ok_or(PacketError::Address)?;
        let image = self.image.get(offset..).ok_or(PacketError::Address)?;
        let stride = job.program_bytes as usize;
        let end = stride.checked_mul(RANKS).ok_or(PacketError::Length)?;
        let programs = image.get(..end).ok_or(PacketError::Length)?;
        let ecb = end.next_multiple_of(256);
        // Check the handoff, rank offsets and static lengths, including
        // switches and padding, before attributing any transfer.
        let lists = engine::ranked_lists(job.program_bytes, None, RANKS)?;
        if (job.program as u32).checked_add(ecb as u32) != Some(job.ecb)
            || !image.get(ecb..ecb + lists.len() * 4).is_some_and(|data| {
                data.iter()
                    .copied()
                    .eq(lists.into_iter().flat_map(u32::to_le_bytes))
            })
        {
            return Err(PacketError::Job);
        }
        let words = programs
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        let n = stride / 4;
        let mut at = 0;
        let mut ordinal = 0;
        let mut has_copy = false;
        let banks = 1 + u32::from(self.edma_bank_counter != 0);
        let mut receipts = 0;
        while at < n {
            // An arm and a fence occupy six words. A receipt is a
            // four-word MSG_LONG with EB and MB, adding one to the SOB.
            // A real copy and a padding slot both occupy six words.
            let first = words.get(at..n).ok_or(PacketError::Length)?;
            let signal = matches!(first, [g2cf_proto::network::sm2::SOB_ADD_ONE, 0xa300_0000, ..]);
            let wait = !signal && first.get(1) == Some(&0xa300_0000);
            let len = if signal { 4 } else { 6 };
            if first.len() < len
                || (signal && !has_copy)
                || (wait && (has_copy || first.len() == len))
            {
                return Err(PacketError::Job);
            }
            if signal || wait {
                sync.check(first, signal, receipts)?;
                receipts += u32::from(signal);
                if receipts > banks {
                    return Err(PacketError::Sync);
                }
            }
            let mut padded = false;
            for rank in 0..RANKS {
                let i = rank * n + at;
                let p = &words[i..i + len];
                if signal {
                    if p != &first[..4] {
                        return Err(PacketError::Sync);
                    }
                } else if wait {
                    if p[0..2] != first[..2]
                        || p[4..] != qman_fence3()
                        || p[3] != first[3]
                        || Some(p[2]) != first[2].checked_add(4 * rank as u32)
                    {
                        return Err(PacketError::Sync);
                    }
                } else if p.chunks_exact(2).all(|pair| pair == qman_nop()) {
                    // The encoder assigns the first active row to rank 0.
                    if rank == 0 {
                        return Err(PacketError::Empty);
                    }
                    padded = true;
                } else {
                    let src = u64::from(p[2]) | u64::from(p[3]) << 32;
                    let dst = u64::from(p[4]) | u64::from(p[5]) << 32;
                    let bytes = p[0];
                    if padded
                        || p[1] != 0x8900_0000
                        || (src | dst | u64::from(bytes)) & 127 != 0
                        || !device_span(src, bytes)
                        || !device_span(dst, bytes)
                        || src.abs_diff(dst) < u64::from(bytes)
                    {
                        return Err(PacketError::Job);
                    }
                    out.push(EdmaIssue {
                        dispatch,
                        ordinal,
                        rank: rank as u16,
                        src,
                        dst,
                        bytes,
                    });
                }
            }
            if !wait {
                has_copy = !signal;
                ordinal += u32::from(has_copy);
            }
            at += len;
        }
        if has_copy || ordinal == 0 || receipts != banks {
            return Err(PacketError::Job);
        }
        Ok(())
    }
}
