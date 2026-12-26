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
    pub(crate) fn exchange_counters(&self) -> [u32;4] {
        let [mme,tpc] = self.counters();
        let [a,b] = self.edma_counters();
        [mme,tpc,a,b]
    }

    fn exchange_jobs(&self, i: usize) -> Result<Vec<(Job,u32,u32)>> {
        match *self.dispatches.get(i).ok_or(PacketError::Job)? {
            Dispatch::Single(job, d, s) => Ok(vec![(job,d,s)]),
            Dispatch::ExternalSignal(job) | Dispatch::ExternalWait(job) => Ok(vec![(job,1,1)]),
            Dispatch::Pipeline(pair) | Dispatch::Fused(pair) | Dispatch::Independent(pair) => Ok(pair.to_vec()),
            _ => Err(PacketError::UnsupportedExchangePath),
        }
    }

    pub(crate) fn exchange_lists(&self, i: usize) -> Result<Vec<ExchangeList>> {
        self.exchange_jobs(i)?.into_iter().map(|(job,d,s)| self.exchange_list(job,d,s)).collect()
    }

    // Offline replay checks the actual scheduler stream before following
    // its ECB pointers. Tier B scheduler packets as in Ccb::compute_lists_dispatch.
    pub(crate) fn check_exchange_batches(&self, batches: &[(Vec<u32>,u32)], mut pi: u32,
        stream: u32, cg: Completion) -> Result<()> {
        let mut index=0;
        for (words,count) in batches {
            let mut packets = Vec::new();
            let mut rest = words.as_slice();
            while let Some(&header) = rest.first() {
                let opcode = header & 31;
                let n = match opcode {
                    5 => 1 + (header >> 5) as usize,
                    9 => 2 + 2*((header >> 5)&7) as usize,
                    6|7 => 3,
                    3 => 2,
                    _ => return Err(PacketError::Job),
                };
                if (pi as usize % 256)+4*n > 256 || n>rest.len() { return Err(PacketError::Length); }
                if opcode!=5 { packets.push(&rest[..n]); }
                else if rest[1..n].iter().any(|&word| word!=0) { return Err(PacketError::Job); }
                rest = &rest[n..];
                pi = pi.wrapping_add(4*n as u32);
            }
            let mut packets=packets.into_iter();
            for _ in 0..*count {
                let jobs = self.exchange_jobs(index)?;
                let mut groups = 0;
                let mut target = 1;
                let mut set = 0;
                for (rank,(job,..)) in jobs.iter().enumerate() {
                    let update = packets.next().ok_or(PacketError::Job)?;
                    let ctx = job.context.is_some();
                    let addr = |w:&[u32]| u64::from(w[0]) | (u64::from(w[1])<<32);
                    if update.len()!=if ctx {8} else {6} || update[0]&31!=9
                        || update[1]!=job.group as u32 || addr(&update[2..])!=job.program
                        || addr(&update[4..])!=job.program || ctx.then(||addr(&update[6..]))!=job.context
                    { return Err(PacketError::Job); }
                    groups |= update[1] << (8*rank);
                    target += job.group.expected_completions();
                    if ctx { set=3<<23; }
                }
                let n = jobs.len() as u32;
                let barrier = packets.next().ok_or(PacketError::Job)?;
                if barrier!=[6|(cg.index<<5)|(target<<9)|set|(n<<28),groups,0] {
                    return Err(PacketError::Completion);
                }
                for (job,d,s) in jobs {
                    let list = packets.next().ok_or(PacketError::Job)?;
                    if list.len()!=3 || list[0]&31!=7 || (list[0]>>7)&7!=stream
                        || (list[0]>>10)&15!=job.group as u32 || list[2]!=job.ecb
                        || list[1]&0xffff!=d || list[1]>>16!=if job.per_engine {s} else {0}
                        || (list[0]>>14)&3!=u32::from(s==1)+2*u32::from(d==1)
                    { return Err(PacketError::Job); }
                }
                if packets.next()!=Some(&[3|(u32::from(cg.tdr)<<5)|(n<<24),groups][..]) {
                    return Err(PacketError::Completion);
                }
                index+=1;
            }
            if packets.next().is_some() { return Err(PacketError::Job); }
        }
        if index!=self.dispatches.len() { return Err(PacketError::Completion); }
        Ok(())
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
        if job.group == Group::Edma {
            let n = job.program_bytes;
            let lists = engine::ranked_lists(n,None,edma::RANKS)?;
            if (dynamic,stride) != (1,1) || !job.per_engine || job.context.is_some()
                || base != (job.program + u64::from(n)*edma::RANKS as u64).next_multiple_of(256)
                || words(read(base,0,edma::LIST_BYTES as u32)?) != lists
            {
                return Err(PacketError::Job);
            }
            let programs = (0..edma::RANKS as u32).map(|r|
                Ok(vec![words(read(job.program,r*n,n)?)]))
                .collect::<Result<_>>()?;
            return Ok(ExchangeList {group:job.group,programs,contexts:vec![]});
        }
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

// A diagnostic for the exact TPC relay + paired wait shape. Leave all
// monitor, fence and SOB words intact. Only CP0 gains clock messages.
// The two writes use otherwise empty context space of a static-only job.
impl Dag {
    #[cfg(test)]
    pub(crate) fn traced_mme_list(&self, dispatch: usize) -> Result<ExchangeList> {
        let (job,d,s) = self.exchange_jobs(dispatch)?.into_iter().find(|(j,..)| j.group==Group::Mme)
            .ok_or(PacketError::Job)?;
        self.exchange_list(job,d,s)
    }

    pub(crate) fn arrival_markers(&self, storage: Span, copies: &[usize])
        -> Result<(Self,Vec<WorkerSlot>)> {
        let base = self.worker_pages()*PAGE;
        if copies.is_empty() || copies.len()>12 || storage.overlaps(self.image().0)
            || storage.bytes()!=(base+copies.len()*2*PAGE) as u64
            || !core_span(storage.address() as u32,storage.bytes() as u32) {
            return Err(PacketError::CommandSpace);
        }
        let (mut marked,mut slots) = self.worker_markers(
            storage.subspan(0,base as u64).map_err(|_| PacketError::CommandSpace)?)?;
        marked.storage = storage;
        for &d in copies {
            let relay = d.checked_sub(1).ok_or(PacketError::Job)?;
            let a = self.exchange_lists(relay)?;
            let b = self.exchange_lists(d)?;
            let ([prior],[tpc,wait]) = (&a[..],&b[..]) else {return Err(PacketError::Job)};
            if tpc.group!=Group::Tpc || tpc.contexts.len()!=1 { return Err(PacketError::Job); }
            for (index,list) in [(relay,prior),(d,wait)] {
                if list.group!=Group::Mme || !list.contexts.is_empty() || list.programs.len()!=2 {
                    return Err(PacketError::Job);
                }
                let w = &list.programs[0][0];
                // Both gates arm row 640 on the same already published
                // signal. In the relay the remainder is twelve TPC posts.
                // In the wait it starts with the actual arrival arm/fence.
                let msg = sync::message(g2cf_proto::network::sm2::SM2_MON_ARM_BASE_64+4*640,0);
                if w.len()<16 || prior.programs[0][0].get(..6)!=Some(&w[..6])
                    || w[1..4]!=msg[1..] || w[4..6]!=qman_fence3() {
                    return Err(PacketError::Sync);
                }
                let cut = if index==relay {
                    if w.len()!=54 || (0..12).any(|i| w[6+i*4..10+i*4]!=
                        sync::message(sync::fence_address(Group::Tpc,2*i as u32),1)) {
                        return Err(PacketError::Sync);
                    }
                    w.len()
                } else {
                    if w[7..10]!=msg[1..] || w[10..12]!=qman_fence3() ||
                        w[13]!=engine::qman_timestamp(storage.address(),false)?[1] {
                        return Err(PacketError::Sync);
                    }
                    6
                };
                let offset = marked.image.len()+CONTEXT;
                let addr = storage.address()+offset as u64;
                let mut programs = engine::qman_timestamp(addr,false)?.to_vec();
                programs.extend(&w[..cut]);
                programs.extend(engine::qman_timestamp(addr+128,false)?);
                programs.extend(&w[cut..]);
                programs.extend(&list.programs[1][0]);
                for _ in 0..4 { programs.extend(qman_nop()); }
                let job = marked.stage_page(Group::Mme,&programs,true,None)?;
                match &mut marked.dispatches[index] {
                    Dispatch::Single(j,1,1) if index==relay => *j=job,
                    Dispatch::Independent([_,(j,1,1)]) if index==d => *j=job,
                    _ => return Err(PacketError::Job),
                }
                slots.push(WorkerSlot {dispatch:index,group:Group::Mme,rank:0,offset});
            }
        }
        Ok((marked,slots))
    }
}
