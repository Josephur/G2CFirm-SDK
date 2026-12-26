// SPDX-License-Identifier: MIT OR Apache-2.0
//! Resolve the actual dynamic and static ECB lists for offline exchange replay.
use super::*;

pub(crate) struct ExchangeList {
    pub group: Group,
    // [physical list][WD]. A static-only list has one program and no context.
    pub programs: Vec<Vec<Vec<u32>>>,
    pub contexts: Vec<Vec<u32>>,
}

impl Dag {
    pub(crate) fn exchange_lists(&self, i: usize) -> Result<Vec<ExchangeList>> {
        match *self.dispatches.get(i).ok_or(PacketError::Job)? {
            Dispatch::Single(job, d, s) => Ok(vec![self.exchange_list(job,d,s)?]),
            Dispatch::ExternalSignal(job) | Dispatch::ExternalWait(job) =>
                Ok(vec![self.exchange_list(job,1,1)?]),
            Dispatch::Pipeline(pair) => pair.into_iter()
                .map(|(job,d,s)| self.exchange_list(job,d,s)).collect(),
            _ => Err(PacketError::UnsupportedExchangePath),
        }
    }

    fn exchange_list(&self, job: Job, dynamic: u32, stride: u32) -> Result<ExchangeList> {
        let read = |base: u64, off: u32, bytes: u32| {
            let pos = base.checked_add(u64::from(off))
                .and_then(|a| a.checked_sub(self.storage.address())).ok_or(PacketError::Address)?;
            let end = pos.checked_add(u64::from(bytes)).ok_or(PacketError::Length)?;
            self.image.get(pos as usize..end as usize).ok_or(PacketError::Address)
        };
        let words = |bytes: &[u8]| bytes.chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect::<Vec<_>>();
        let base = (self.storage.address() & !0xffff_ffff) | u64::from(job.ecb);
        let dyn_words = words(read(base,0,dynamic*256)?);
        let mut contexts = vec![];
        if let Some(ctx) = job.context {
            let size = job.group.context_bytes();
            for offset in mme_replay::replay_contexts(&dyn_words,size)?.sources {
                contexts.push(words(read(ctx,offset,size)?));
            }
        } else if dyn_words != static_ecb(job.program_bytes)?[..engine::CHUNK_WORDS] {
            return Err(PacketError::Job);
        }
        let mut programs = vec![];
        for rank in 0..=u32::from(job.per_engine) {
            let list = read(base,(dynamic+rank*stride)*256,stride*256)?;
            let mut descriptors = vec![];
            markers::walk_static(list, |w, off| descriptors.push((w,off)))?;
            if descriptors.len() != contexts.len().max(1) { return Err(PacketError::Job); }
            let mut lane = vec![];
            for (w,offset) in descriptors {
                let size = (w>>16)&0x1fff;
                engine::check_program_length(size)?;
                if (w & engine::YIELD != 0) != job.context.is_some() || !offset.is_multiple_of(8) {
                    return Err(PacketError::Job);
                }
                lane.push(words(read(job.program,offset,size)?));
            }
            programs.push(lane);
        }
        Ok(ExchangeList { group:job.group, programs, contexts })
    }
}
