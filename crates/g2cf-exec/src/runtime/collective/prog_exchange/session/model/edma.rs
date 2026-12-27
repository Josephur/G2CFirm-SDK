// SPDX-License-Identifier: MIT OR Apache-2.0
//! Decode all five private rank lists. Idle stripes still wait and retire.
use super::*;
use crate::packets::dag::ExchangeList;
use g2cf_proto::network::sm2::SOB_ADD_ONE;

impl Card {
    pub(super) fn edma(&mut self, dag: &Dag, graph: &ExchangeGraph<'_>, dispatch: usize,
        list: ExchangeList) -> Result<()> {
        let ids = dag.dispatch_nodes(dispatch).ok_or("missing eDMA nodes")?;
        if let Some(&id) = ids.iter().find(|&&i| graph.nodes[i].op.is_edma_wait()) {
            let node = &graph.nodes[id];
            let Operation::ExternalWait(wait) = &node.op else { return Err("missing arrival".into()) };
            if list.programs.len()!=5 || !list.contexts.is_empty() { return Err("eDMA wait lists".into()); }
            for (rank,lane) in list.programs.iter().enumerate() {
                let [w] = lane.as_slice() else { return Err("eDMA wait list count".into()) };
                // Check the actual MON_CONFIG and payload, including MSB_SID.
                let row = 642+rank;
                let fence = Dag::exchange_fence(Group::Edma,rank as u32);
                let off = 8+4*rank;
                if dag.configuration().get(off..off+4) != Some(&[
                    (0x10000/4+row,0),(0x8000/4+row,fence as u32),
                    (0xa000/4+row,(fence>>32) as u32),(0xc000/4+row,1)]) {
                    return Err("eDMA waiter monitor routing".into());
                }
                let q = &mut self.queues[3+rank];
                let start = q.len();
                Self::control(q,2+rank,w)?;
                if !matches!(q.back(), Some(Action::Signal(514,SOB_ADD_ONE,1))) {
                    return Err("missing eDMA wait retirement".into());
                }
                if rank == 0 {
                    if !matches!(q.get(start+node.after.len()), Some(Action::Wait(bank,n))
                        if *bank==801+usize::from(wait.arr_bank) && *n==wait.expected_arrivals)
                        || !matches!(q.iter().rev().nth(1),Some(Action::Signal(515,SOB_ADD_ONE,1))) {
                        return Err("eDMA arrival or release".into());
                    }
                } else if q.len()!=start+2 || !matches!(q[start],Action::Wait(515,_)) {
                    return Err("eDMA release gate".into());
                }
            }
            return Ok(());
        }
        let &[id] = ids else { return Err("eDMA dispatch".into()) };
        let node = &graph.nodes[id];
        let Operation::Edma(t) = node.op else { return Err("missing copy".into()) };
        let [(src,..),(dst,..)] = t.views();
        if list.programs.len()!=5 || !list.contexts.is_empty() { return Err("rank list count".into()); }
        for (rank,lane) in list.programs.iter().enumerate() {
            let q = &mut self.queues[3+rank];
            let [w] = lane.as_slice() else { return Err("eDMA list count".into()) };
            if w.len()!=6*(node.after.len()+t.packets())+4 { return Err("eDMA length".into()); }
            let mut packets = w.chunks_exact(6);
            for _ in &node.after {
                let arm = packets.next().unwrap();
                if arm[1]!=PKT_MSG_LONG_EB_MB_CTL || pair(&arm[2..])!=SM2_MON_ARM_BASE_64+4*(642+rank as u64)
                    || arm[4..]!=qman_fence3() { return Err("eDMA gate".into()); }
                let (id,target) = monitor(arm[0])?;
                if !(512..515).contains(&id) { return Err("eDMA dependency".into()); }
                q.push_back(Action::Wait(id,target));
            }
            for (i,w) in packets.by_ref().enumerate() {
                let Some(stripe) = t.slice(rank,i) else {
                    if !w.chunks_exact(2).all(|pair| pair==qman_nop()) { return Err("idle stripe".into()); }
                    continue;
                };
                let (a,b,n) = (pair(&w[2..]),pair(&w[4..]),w[0]);
                if w[1]!=0x8900_0000 || stripe!=(a,b,n) { return Err("LIN_DMA stripe".into()); }
                q.push_back(Action::Copy(src.subspan(a-src.address(),n.into())?,
                    dst.subspan(b-dst.address(),n.into())?));
            }
            let msg = packets.remainder();
            let id = sob_id(pair(&msg[2..]))?;
            if msg[..2]!=[SOB_ADD_ONE,PKT_MSG_LONG_EB_MB_CTL] || id!=514 {
                return Err("eDMA retirement".into());
            }
            q.push_back(Action::Signal(id,msg[0],1));
        }
        Ok(())
    }
}

#[test]
fn every_rank_waits_and_the_last_producer_controls_publication() -> Result<()> {
    use crate::{packets::dag::{EdmaTransfer,ExchangeStepSpec},tpc::Element};
    let m = ExchangeMemory::offline(Arena::hbm(0x1001_6001_8000_0000,2<<20)?.backing())?;
    let commands = Arena::hbm(0x1001_6000_5000_0000,COMMAND_STRIDE)?.backing();
    let input = m.hbm.subspan(0,2048)?;
    let tx = m.hbm.subspan(2048,1024)?;
    let rx = m.hbm.subspan(3072,1024)?;
    let output = m.hbm.subspan(4096,2048)?;
    let step = ExchangeStepSpec::all_gather(vec![tx;2],vec![vec![None,Some(rx)],vec![Some(rx),None]]);
    let plan = ExchangePlan::build(&[0,1],&[step],&[m.dummy_tx;2],&[m.dummy_rx;2],0)?;
    let mut nodes = vec![
        Node {op:Operation::Edma(EdmaTransfer::pitched(input,tx,8,128,[256,128],Element::Bf16)?),after:vec![]},
        Node {op:Operation::ExternalSignal(plan.signal_op(0,0)?),after:vec![0]},
        Node {op:Operation::ExternalWait(plan.wait_op(0,0)?),after:vec![1]},
        Node {op:Operation::Edma(EdmaTransfer::pitched(rx,output,8,128,[128,256],Element::Bf16)?),after:vec![2]},
    ];
    plan.append_closing_nodes(0,&mut nodes,vec![3])?;
    let g = ExchangeGraph {plan:&plan,nodes,buffers:vec![m.hbm],reuse:vec![],kernels:vec![]};
    for tiled in [false,true] {
        let d = g.compile_in(0,m,commands,m.hbm,m.hbm,tiled)?;
        assert_eq!(d.edma_counters(),[10,0]);
        let mut card = Card::decode(&d,&g,[0;48])?;
        let mut image = vec![0xa5;m.hbm.bytes() as usize];
        image[..2048].fill(9);
        let last = std::mem::take(&mut card.queues[7]);
        card.progress(&g,m,&mut image,&mut [])?;
        assert_eq!(card.sob[514],4);
        assert_eq!(card.sob[792..801],[0;9]);
        card.queues[7] = last;
        card.progress(&g,m,&mut image,&mut [])?;
        assert_eq!(card.sob[514],5);
        assert!(card.sob[792..801].contains(&1));
        assert!(card.queues[3..].iter().all(|q| matches!(q.front(),Some(Action::Wait(512,4)))));
        assert_eq!(image[2048..3072],[9;1024]);
        assert_eq!(image[4096..6144],[0xa5;2048]);
        image[3072..4096].fill(17);
        for _ in 0..plan.ports().iter().filter(|p| p.src_card==1).count() {
            card.write(801,SOB_ADD_ONE)?;
        }
        card.progress(&g,m,&mut image,&mut [])?;
        assert_eq!(card.sob[514],10);
        for row in image[4096..6144].chunks_exact(256) {
            assert_eq!(row[..128],[17;128]);
            assert_eq!(row[128..],[0xa5;128]);
        }
        let mut list = d.exchange_lists(2)?.remove(0);
        list.programs[4][0][2] ^= 4;
        assert!(card.edma(&d,&g,2,list).is_err());
    }
    Ok(())
}
