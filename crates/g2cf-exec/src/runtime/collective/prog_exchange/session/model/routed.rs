// SPDX-License-Identifier: MIT OR Apache-2.0
//! The two physical lists must retire the same WD before the cursor moves.
//! Decode the sealed Mode 3 records and the changing route words separately.
use super::*;
use crate::packets::dag::{CompactTrain,DagCompactPlan};
use g2cf_proto::mme_indirect::{
    COMPACT_PASSTHROUGH, CTRL_FLAG_RESET_ON_ALLOC_BARRIER, CTRL_FLAG_RESET_ON_DISPATCH_ECB,
    G2CF_HBM_WINDOW_MASK, G2cfMmeCompactRun, G2cfMmeCompactSlot, validate_ctrl_config,
};

pub(super) struct Cursor {
    runs: Vec<G2cfMmeCompactRun>,
    base: u64,
    next: u32,
    routed: u32,
    expected: [u32;2],
}

impl Cursor {
    pub fn new(plan: &DagCompactPlan) -> Result<Self> {
        let cfg = &plan.cfg;
        validate_ctrl_config(cfg).map_err(|e| format!("invalid Compact control {e}"))?;
        if plan.resets_wd_seq || cfg.flags & (CTRL_FLAG_RESET_ON_ALLOC_BARRIER | CTRL_FLAG_RESET_ON_DISPATCH_ECB) != 0
            || cfg.table_hbm_addr()!=plan.table_span.address() || cfg.router_entries!=plan.total_mme_wds {
            return Err("Compact control resets or aliases the exchange cursor".into());
        }
        let runs = plan.validate_caps(
            crate::runtime::compute::mme::pair::SRAM_B_CAPS
                | crate::runtime::compute::mme::pair::LATER_CAPS,
        )?;
        let base = (cfg.table_hbm_addr() & !u64::from(G2CF_HBM_WINDOW_MASK)) | u64::from(cfg.router_hbm_off);
        Ok(Self {runs,base,next:0,routed:0,expected:[plan.total_mme_wds,plan.compact_wds]})
    }

    pub fn issue(&mut self, op: &Operation, part: u32, memory: ExchangeMemory,
        buf: &mut [u8], resident: &mut [(Span,Vec<u8>)]) -> Result<bool> {
        let index = self.next;
        let run = self.runs.iter().find(|r| r.end>index).ok_or("Compact cursor beyond last run")?;
        let addr = self.base + u64::from(index)*4;
        let span = Arena::hbm(addr,4)?.backing();
        let word = G2cfMmeCompactSlot::from_le_bytes(mapped(memory,buf,resident,span,4)?)
            .map_err(|_|"truncated Compact route")?;
        self.next += 1;
        let Operation::CompactMme(train) = op else {
            if run.flags!=COMPACT_PASSTHROUGH || word!=Default::default() {
                return Err("nonzero or misordered passthrough route".into());
            }
            return Ok(false);
        };
        let local = train.runs().iter().find(|r| r.end>part).ok_or("missing train record")?;
        let offset = index.checked_sub(part).ok_or("invalid Compact cursor")?;
        let expected = G2cfMmeCompactRun {end:offset+local.end,..*local};
        if train.routes().address()+u64::from(part)*4!=addr || *run!=expected {
            return Err("wrong Compact run, table or cursor".into());
        }
        word.validate(run).map_err(|f| format!("bad Compact route {index} fault {f}"))?;
        self.routed += 1;
        if word.m_rows != 0 { identity(train,part,word,memory,buf,resident)?; }
        Ok(true)
    }

    pub fn finish(&self) -> Result<()> {
        if [self.next,self.routed]!=self.expected { return Err("incomplete Compact WD counts".into()); }
        Ok(())
    }
}

// A nonzero bank tests that the dynamic B patch overrides the template.
fn identity(train: &CompactTrain, part: u32, word: G2cfMmeCompactSlot, memory: ExchangeMemory,
    buf: &mut [u8], resident: &mut [(Span,Vec<u8>)]) -> Result<()> {
    let k = train.k();
    if train.input_width() != 2
        || train.stores_fp32()
        || train.product().is_some()
        || train.n() != k
        || train.row_strides() != [k; 3]
    {
        return Err("model requires dense BF16 Compact identity".into());
    }
    let offset = u64::from(word.expert_id)*u64::from(train.stride_bytes());
    let bank = train.b().subspan(offset,u64::from(k)*u64::from(k)*2)?;
    let b = mapped(memory,buf,resident,bank,bank.bytes() as usize)?;
    for (i,element) in b.chunks_exact(2).enumerate() {
        let bits = if i / k as usize == i % k as usize {0x3f80u16} else {0};
        if element!=bits.to_le_bytes() { return Err("model requires identity in selected B bank".into()); }
    }
    let step = u64::from(train.rows())*u64::from(k)*2;
    let used = u64::from(word.m_rows)*u64::from(k)*2;
    let a = train.a().subspan(u64::from(part)*step,used)?;
    let c = train.c().subspan(u64::from(part)*step,used)?;
    let data = mapped(memory,buf,resident,a,used as usize)?.to_vec();
    mapped(memory,buf,resident,c,used as usize)?.copy_from_slice(&data);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packets::dag::ExchangeStepSpec;
    use g2cf_mme_desc::{Bf16Matrix, Gemm, Input};

    #[test]
    fn one_cursor_across_cuts_both_ranks_and_reused_scratch() -> Result<()> {
        let m = ExchangeMemory::offline(Arena::hbm(0x1001_6000_8000_0000,2<<20)?.backing())?;
        let commands = Arena::hbm(0x1001_6000_5000_0000,COMMAND_STRIDE)?.backing();
        let owner = CompactOwner {
            table:Arena::hbm(0x1001_6000_8100_0000,512<<10)?.backing(), depth:128,
            caps:crate::runtime::compute::mme::pair::PROFILE_CAPS
                | g2cf_proto::mme_indirect::CAP_COMPACT_EARLY_END,
        };
        let block = |i:u64| m.hbm.subspan(i*8192,8192).unwrap();
        let bank = m.hbm.subspan(8192,16384)?;
        let route = m.hbm.subspan(1<<18,128)?;
        let gemm = |a,c| {
            let mat = |s:Span| Bf16Matrix::new(s.address(),s.bytes(),64);
            Operation::Gemm(Gemm::bf16(64,64,64,mat(block(a)),mat(block(2)),mat(block(c))).unwrap())
        };
        let train = |a,c,index:u64| -> Result<_> {
            Ok(Operation::CompactMme(CompactTrain::packed(64,64,16,4,&[(4,Input::Bf16)],
                block(a),bank,2,block(c),route.subspan(index*4,16)?)?))
        };
        let step = ExchangeStepSpec::all_gather(vec![block(4);2],
            vec![vec![None,Some(block(5))],vec![Some(block(5)),None]]);
        let plan = ExchangePlan::build(&[0,2],&[step],&[m.dummy_tx;2],&[m.dummy_rx;2],0)?;
        let mut graphs = vec![];
        let mut images = vec![vec![0;m.hbm.bytes() as usize];2];
        for (card,image) in images.iter_mut().enumerate() {
            let mut nodes = vec![
                Node {op:gemm(0,3),after:vec![]},
                Node {op:train(3,4,1)?,after:vec![0]},
                Node {op:Operation::ExternalSignal(plan.signal_op(card,0)?),after:vec![1]},
                Node {op:gemm(0,6),after:vec![2]},
                Node {op:Operation::ExternalWait(plan.wait_op(card,0)?),after:vec![2]},
                Node {op:train(5,7,6)?,after:vec![4]},
                Node {op:gemm(7,3),after:vec![5]},
            ];
            plan.append_closing_nodes(card,&mut nodes,vec![3,6])?;
            graphs.push(ExchangeGraph {plan:&plan,nodes,buffers:vec![m.hbm],
                reuse:vec![block(3)],kernels:vec![]});
            image[..8192].fill(0x3e+card as u8);
            for i in 0..64 {
                let pos = 16384+130*i;
                image[pos..pos+2].copy_from_slice(&0x3f80u16.to_le_bytes());
            }
            image[24576..65536].fill(0xa5);
            for i in (1..5).chain(6..10) {
                let offset = (1<<18)+4*i;
                image[offset..offset+4].copy_from_slice(&G2cfMmeCompactSlot {expert_id:1,m_rows:16}.to_le_bytes());
            }
        }
        let g = &graphs[0];
        assert!(g.compile(0,m,commands).is_err());
        for layout in [ExchangeLayout::Plain,ExchangeLayout::Mixed,ExchangeLayout::Tiled] {
            let d = g.compile_routed(0,m,commands,owner,layout)?;
            if layout==ExchangeLayout::Tiled {
                let pool = SyncPool::new(SM2_BASE_64,512,8,640,24)?;
                let direct = Dag::new_tiled_mixed_routed_reusing(&g.nodes,&g.buffers,
                    &g.reuse,commands,&[],&pool,owner)?;
                assert_eq!(direct.image(),d.image());
            }
            let p = d.compact_plan().unwrap();
            assert_eq!((p.total_mme_wds,p.compact_wds),(11,8));
            let mut card = Card::decode(&d,g,[0;48])?;
            let mut image = images[0].clone();
            assert!(card.progress(g,m,&mut image,&mut [])?);
            assert!(!card.progress(g,m,&mut image,&mut [])?);
            assert_eq!(card.routing.unwrap().next,6);
            assert_eq!(&image[32768..40960],&image[..8192]);
            assert!(card.sob[792..801].contains(&1));
            assert!(image[57344..65536].iter().all(|&b| b==0xa5));
            assert!(matches!(card.queues[0].front(),Some(Action::Wait(801,_))));
            assert!(matches!(card.queues[1].front(),Some(Action::Fence(1))));
            let mut result = images.clone();
            ExchangeGraph::replay_routed(&graphs,&[m;2],&mut result,&[owner;2],layout)?;
            for c in 0..2 {
                assert_eq!(&result[c][24576..32768],&images[1-c][..8192]);
            }
            for i in [0,1,5,6,10] {
                let mut bad = images.clone();
                bad[1][(1<<18)+4*i] ^= 1;
                assert!(ExchangeGraph::replay_routed(&graphs,&[m;2],&mut bad,&[owner;2],layout).is_err());
            }
        }
        graphs[0].nodes[5].op = train(5,7,5)?;
        assert!(graphs[0].compile_routed(0,m,commands,owner,ExchangeLayout::Tiled).is_err());
        Ok(())
    }
}
