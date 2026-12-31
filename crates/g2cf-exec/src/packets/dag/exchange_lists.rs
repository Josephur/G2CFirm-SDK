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
            Dispatch::Three(jobs) => Ok(jobs.to_vec()),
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

    /// Trailing scratch pages required by [`Self::exchange_span_markers`].
    pub(crate) const EXCHANGE_SPAN_PAGES: usize = 2;
    /// Byte offset of the 32-bit 50 MHz PSOC entry timestamp inside scratch page 0.
    pub(crate) const EXCHANGE_SPAN_ENTRY_OFFSET: usize = CONTEXT;
    /// Byte offset of the 32-bit 50 MHz PSOC exit timestamp inside scratch page 0.
    pub(crate) const EXCHANGE_SPAN_EXIT_OFFSET: usize = CONTEXT + 128;

    /// Build a 2-page scratch-backed wrapper around a joined exchange [`Dag`]
    /// recording 50 MHz PSOC timestamps on MME CP0 at program entry (immediately
    /// ahead of dispatch 0) and program exit (after monitor 640 gates on every
    /// non-zero final compute SOB `512..=515` with `EB=1`, proving all MME, TPC,
    /// eDMA, and external-wait work retired).
    ///
    /// Leaves all original command pages, ECBs, Compact tables, WDs, route cursors,
    /// SOB totals, and wire exchanges untouched. Adds two static-only MME dispatches
    /// (`+2` compute CG credits) in `scratch`.
    pub(crate) fn exchange_span_markers(&self, scratch: Span) -> Result<Self> {
        use g2cf_proto::network::sm2::{
            COMPUTE_MON_BASE, COMPUTE_SOB_BASE, SM2_MON_ARM_BASE_64, SOB_MAX_VAL,
        };
        let bytes = Self::EXCHANGE_SPAN_PAGES * PAGE;
        if self.external_exchanges == 0 || self.updates_outputs || self.dispatches.is_empty() {
            return Err(PacketError::Job);
        }
        if scratch.bytes() != bytes as u64
            || !scratch.address().is_multiple_of(PAGE as u64)
            || !core_span(scratch.address() as u32, bytes as u32)
            || (scratch.address() as u32) >> 28 != 5
            || scratch.overlaps(self.image().0)
        {
            return Err(PacketError::Address);
        }
        // Monitor 640 (`COMPUTE_MON_BASE`) must be configured with `MSB_SID == 0`
        // targeting MME CP0 `CP_FENCE3_RDATA_4` (always true for checked compute DAGs).
        const MON_CONFIG_WORD_BASE: usize = 0x10000 / 4;
        if self.configuration.len() < 4
            || self.configuration[0] != (MON_CONFIG_WORD_BASE + COMPUTE_MON_BASE as usize, 0)
        {
            return Err(PacketError::Sync);
        }
        let mut wrapper = Self {
            storage: scratch,
            image: Vec::with_capacity(bytes),
            dispatches: Vec::with_capacity(self.dispatches.len() + 2),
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
        };
        let entry_addr = scratch.address() + Self::EXCHANGE_SPAN_ENTRY_OFFSET as u64;
        let exit_addr = scratch.address() + Self::EXCHANGE_SPAN_EXIT_OFFSET as u64;

        // Page 0: static-only MME CP0 entry timestamp (MB=1, EB=0), CP1 NOPs.
        let mut entry_words = engine::qman_timestamp(entry_addr, false)?.to_vec();
        entry_words.extend(qman_nop());
        entry_words.extend(qman_nop());
        let entry_job = wrapper.stage_page(Group::Mme, &entry_words, true, None)?;

        // Page 1: static-only MME CP0 exit gates on all non-zero compute SOBs
        // (`512` MME, `513` TPC, `514`/`515` eDMA) via monitor 640 + `CP_FENCE3`,
        // followed by exit timestamp (`EB=1, MB=1`), CP1 padded with NOPs.
        let arm_addr = SM2_MON_ARM_BASE_64 + 4 * u64::from(COMPUTE_MON_BASE);
        let mut exit_cp0 = Vec::new();
        for (idx, &target) in self.exchange_counters().iter().enumerate() {
            if target == 0 {
                continue;
            }
            if target > SOB_MAX_VAL {
                return Err(PacketError::Sync);
            }
            let sob_id = COMPUTE_SOB_BASE + idx as u32;
            let mask = 0xffu32 ^ (1u32 << (sob_id & 7));
            let arm_val = ((sob_id >> 3) & 0xff) | (mask << 8) | (target << 17);
            exit_cp0.extend(sync::message(arm_addr, arm_val));
            exit_cp0.extend(qman_fence3());
        }
        exit_cp0.extend(engine::qman_timestamp(exit_addr, true)?);
        if exit_cp0.len() % 2 != 0 {
            return Err(PacketError::Length);
        }
        let mut exit_words = exit_cp0.clone();
        for _ in 0..(exit_cp0.len() / 2) {
            exit_words.extend(qman_nop());
        }
        let exit_job = wrapper.stage_page(Group::Mme, &exit_words, true, None)?;
        if wrapper.image.len() != bytes {
            return Err(PacketError::Length);
        }

        wrapper.dispatches.push(Dispatch::Single(entry_job, 1, 1));
        wrapper.dispatches.extend_from_slice(&self.dispatches);
        wrapper.dispatches.push(Dispatch::Single(exit_job, 1, 1));
        Ok(wrapper)
    }

    /// Decode the prepended entry and appended exit MME static lists from a
    /// [`Self::exchange_span_markers`] wrapper for offline verification.
    #[cfg(test)]
    pub(crate) fn exchange_span_boundary_lists(&self) -> Result<(ExchangeList, ExchangeList)> {
        let last = self.dispatches.len().checked_sub(1).ok_or(PacketError::Empty)?;
        if last < 2 {
            return Err(PacketError::Job);
        }
        let mut entry = self.exchange_lists(0)?;
        let mut exit = self.exchange_lists(last)?;
        if entry.len() != 1 || exit.len() != 1 {
            return Err(PacketError::Job);
        }
        Ok((entry.pop().unwrap(), exit.pop().unwrap()))
    }
}
