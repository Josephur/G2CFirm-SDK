// SPDX-License-Identifier: MIT OR Apache-2.0
//! Gate each physical queue on publication. Reclaim in barrier order even
//! when later independent lists finish before a stalled earlier consumer.
use super::*;
use crate::scal::CompletionGroupInfoV3;

pub(super) struct Stream {
    queue: ExchangeQueue,
    active: Option<u64>,
    completed: usize,
    #[cfg(test)]
    stopped: bool,
    pub(super) lanes: Vec<u8>,
}

impl Stream {
    pub(super) fn decode(dag: &Dag, cg: Completion) -> Result<Option<Self>> {
        // Exercise both a fetch cut and the 32-bit producer-index wrap.
        let pi = u32::MAX-63;
        let batches = dag.exchange_batches(Ccb::new(pi,256,64)?,1,cg,[4,24],128)?;
        dag.check_exchange_batches(&batches,pi,1,cg)?;
        if batches.len()==1 { return Ok(None); }
        let state = CompletionGroupInfoV3 {sos_num:128,force_order:1,force_order_inc_value:1,
            ..Default::default()};
        let queue = ExchangeQueue::new(state,pi,64,batches,dag.increments())?;
        Ok(Some(Self {queue,active:None,completed:0,
            #[cfg(test)] stopped:false,
            lanes:vec![0;dag.increments() as usize]}))
    }

    pub(super) fn fill(&mut self) -> Result<bool> {
        #[cfg(test)]
        if self.stopped { return Ok(false); }
        if !self.queue.pending() { return Ok(false); }
        self.queue.model_progress(self.completed as u64)?;
        let mut moved = false;
        while self.queue.issue_ready(&mut self.active,|_| Ok(()))? { moved=true; }
        Ok(moved)
    }

    pub(super) fn issued(&self, i: usize) -> bool { (i as u64)<self.queue.published() }

    pub(super) fn retire(&mut self, i: usize) -> Result<()> {
        if !self.issued(i) || self.lanes[i]==0 { return Err("unissued or repeated completion".into()); }
        self.lanes[i]-=1;
        while self.lanes.get(self.completed)==Some(&0) { self.completed+=1; }
        Ok(())
    }

    pub(super) fn finish(&self) -> Result<()> {
        let (_,empty,credits,bytes) = self.queue.stats();
        if self.completed!=self.lanes.len() || self.active!=Some(self.completed as u64)
            || self.queue.pending() || credits>=128 || bytes>65280 || empty!=0 {
            return Err("incomplete or overcommitted compute queue".into());
        }
        Ok(())
    }
}

// An offline abort after several refills. Fully drain only the published
// prefix, leaving the suffix unreachable even after both banks are raised.
#[cfg(test)]
pub(in crate::runtime::collective::prog_exchange) fn stop_in_window(
    dag:&Dag,g:&ExchangeGraph<'_>,m:ExchangeMemory,mut image:Vec<u8>,digest:[u8;48]
) -> Result<()> {
    let mut card = Card::decode(dag,g,digest)?;
    for k in 0..50 {
        assert!(card.progress(g,m,&mut image,&mut [])?);
        let wait = g.plan.wait_op(0,k)?;
        for _ in 0..wait.expected_arrivals { card.write(801+(k&1),SOB_ADD_ONE)?; }
    }
    card.progress(g,m,&mut image,&mut [])?;
    let q = card.stream.as_mut().ok_or("expected a long program")?;
    let target = q.queue.published();
    assert!(q.queue.pending() && target>126 && target>q.completed as u64);
    q.stopped=true;
    // Model the post-disarm disposal path. No NIC is running at this point.
    let bound = PROG_MAX_EXCHANGES * g.plan.sob_budget(true).max_arr_sob_value;
    let release = sob_set(u16::try_from(bound)?).map_err(|_| "invalid disposal bound")?;
    for id in [801,802] { card.write(id,release)?; }
    assert!(card.progress(g,m,&mut image,&mut [])?);
    let q = card.stream.as_ref().unwrap();
    assert_eq!(q.completed as u64,target);
    assert_eq!(q.active,Some(target));
    assert!(q.queue.pending());
    assert!(q.finish().is_err());
    assert!(!card.progress(g,m,&mut image,&mut [])?);
    // A cut must not drop or repeat a scheduler command. Corrupt a
    // subsequent batch while retaining the same number of bytes.
    let cg = Completion {index:1,tdr:true,force_order_inc:1};
    let mut batches = dag.exchange_batches(Ccb::new(0,256,64)?,1,cg,[4,24],128)?;
    batches[1].0[2] ^= 128;
    assert!(dag.check_exchange_batches(&batches,0,1,cg).is_err());
    Ok(())
}
