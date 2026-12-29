// SPDX-License-Identifier: MIT OR Apache-2.0
//! Stock ECB/QMAN replay for the exchange model. Check both descriptor banks
//! against the validated matrix views before interpreting any work.
use super::*;
use crate::packets::dag::{DispatchInfo, ExchangeList, accesses};
use g2cf_mme_desc::{BLayout, CMD_COMMIT, Input};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Work {
    pub dispatch: usize,
    pub node: usize,
    pub part: u32,
    pub last: bool,
    pub waits: [u32;2],
    pub increment: u32,
}

// Tier B gaudi2_arc_eng_packets.h. Wait deltas accumulate per consuming
// list. The TPC threshold starts at 32 and MME at 1.
fn waits(current: &mut [u32;2], mask: u32, delta: u32) -> Result<()> {
    if mask > 3 { return Err("unsupported virtual wait mask".into()); }
    for (i, value) in current.iter_mut().enumerate() {
        let bit = 1-i;
        let inc = (delta >> (16*bit)) & 0xffff;
        if (inc != 0) != (mask & (1<<bit) != 0) {
            return Err("mismatched virtual wait delta".into());
        }
        *value = value.checked_add(inc).filter(|&n| n <= 32767).ok_or("virtual wait overflow")?;
    }
    Ok(())
}

// Tier B gaudi2_packets.h and mme_ctrl_lo_regs.h. Decode WREG_32,
// WREG_BULK and NOP. A new architectural bank starts at each list.
fn registers(bank: &mut [u32;182], mut w: &[u32], first: bool) -> Result<()> {
    if first && (w.len()!=184 || w[0]!=91 || w[1]!=0xc2b0_0800) {
        return Err("missing initial MME descriptor".into());
    }
    loop {
        let &[val, ctl, ref rest @ ..] = w else { return Err("short MME update".into()); };
        let offset = (ctl >> 8) & 0xffff;
        if ctl & 0xb000_00ff != 0x8000_0000 { return Err("invalid MME write flags".into()); }
        match (ctl>>24) & 15 {
            1 | 2 => {
                let pos = offset.checked_sub(0xb008).ok_or("MME register before descriptor")? as usize/4;
                if ctl >> 24 & 15 == 1 {
                    if offset % 4 != 0 { return Err("unaligned MME word".into()); }
                    *bank.get_mut(pos).ok_or("MME descriptor overflow")? = val;
                    w = rest;
                } else {
                    if offset % 8 != 0 || !(1..=91).contains(&val) { return Err("bad MME bulk".into()); }
                    let count = 2*val as usize;
                    bank.get_mut(pos..pos+count).ok_or("MME bulk overflow")?
                        .copy_from_slice(rest.get(..count).ok_or("truncated MME descriptor")?);
                    w = &rest[count..];
                }
            }
            10 if val == 0 && offset == 0 => w = rest,
            _ => return Err("unsupported MME packet".into()),
        }
        if (ctl & (1<<30) != 0) != w.is_empty() { return Err("MME switch mismatch".into()); }
        if w.is_empty() { return Ok(()); }
    }
}

fn descriptor(op: &Operation, cp: u32, part: u32) -> Result<[u32;182]> {
    let desc = match op {
        Operation::CompactMme(t) => t.plans().get(part as usize)
            .ok_or("Compact template outside train")?.descriptor(0,cp,0),
        Operation::Gemm(g) => g.descriptor(part,cp,0),
        Operation::Fp32(g) => g.descriptor(part,cp,0),
        Operation::DenseF32(g) => g.selected_descriptor(part,cp,0),
        Operation::Reduction(r) => r.descriptors(cp).map(|d| d[part as usize].clone()),
        _ => return Err("missing MME product".into()),
    }.map_err(|e| format!("MME descriptor {e:?}"))?;
    Ok(*desc.words())
}

impl Card {
    pub(super) fn compute(&mut self, dag: &Dag, graph: &ExchangeGraph<'_>, dispatch: usize,
        list: ExchangeList, digest: [u8;48]) -> Result<()> {
        let ids = dag.dispatch_nodes(dispatch).ok_or("no nodes for work")?;
        let Some(DispatchInfo::Work { tile, .. }) = dag.dispatch_map().and_then(|m| m.get(dispatch)) else {
            return Err("missing work ordinal".into());
        };
        let mut thresholds = [0;2];
        let mut wd = 0;
        let mut sequence = crate::tpc::LaunchSequence::default();
        let mut banks = [[0u32;182];2];
        for &node in ids {
            let op = &graph.nodes[node].op;
            if let Operation::Tpc(t) = op {
                if list.group != Group::Tpc { continue; }
                let ctx = list.contexts.get(wd).ok_or("missing TPC context")?;
                let w = &list.programs[0][wd];
                let q = &mut self.queues[2];
                let prog = if w.starts_with(&qman_fence3()) {
                    for rank in 2..26 { q.push_back(Action::Fence(rank)); }
                    &w[2..]
                } else { w };
                let mut expected = vec![];
                sequence.append(t,&mut expected)?;
                let inc = if wd == 0 {32} else {1};
                let mut context = *t.context();
                context[15] |= ctx[15] & (3<<16);
                context[16] = inc << 16;
                context[17] = ctx[17];
                waits(&mut thresholds, (ctx[15]>>16)&3, ctx[17])?;
                let copy = t.digest == digest && t.scalars().is_empty();
                let words = t.digest == Plan {kernel:Pointwise::U32XorAdd,unroll:1}.pin()?
                    && t.scalars().len() == 2;
                let lanes = if words {64} else {128};
                let supported_tpc = if copy || words {
                    t.views.len() == 2
                        && t.views[0].span.bytes() == t.views[1].span.bytes()
                        && t.views
                            .iter()
                            .all(|v| v.tensor.size[0] == lanes && (v.tensor.size[1] <= 1 || v.tensor.stride[1] == lanes))
                } else if let Some(reduce) =
                    crate::tpc::native::reduce::FixedOrderReduce::identify(&t.digest)
                {
                    let lanes = reduce.dtype.lanes_per_row();
                    let elem = reduce.dtype.element();
                    t.views.len() == reduce.inputs + 1
                        && t.views
                            .iter()
                            .all(|v| {
                                v.span.bytes() == t.views[0].span.bytes()
                                    && v.operand.element() == elem
                                    && v.tensor.size[0] == lanes
                                    && (v.tensor.size[1] <= 1 || v.tensor.stride[1] == lanes)
                            })
                } else {
                    false
                };
                if !supported_tpc || expected != prog || ctx.as_slice() != context {
                    return Err("model requires a dense native BF16 copy, U32 XOR-add or pinned fixed-order reduction, unroll 1".into());
                }
                q.push_back(Action::Work(Work {dispatch,node,part:0,last:true,
                    waits:thresholds,increment:inc}));
                wd += 1;
                continue;
            }
            if list.group != Group::Mme || op.is_edma_wait() { continue; }
            let count = match op {
                Operation::Gemm(g) => g.tile_count(),
                Operation::Fp32(g) => g.tile_count(),
                Operation::DenseF32(_) => 1,
                Operation::Reduction(_) => 2,
                Operation::CompactMme(t) => t.slots(),
                _ => return Err("unsupported modeled operation".into()),
            };
            let start = if wd == 0 {*tile} else {0};
            let end = count.min(start+(list.contexts.len()-wd) as u32);
            for part in start..end {
                let ctx = &list.contexts[wd];
                let increment = u32::from(!matches!(op,Operation::Reduction(_)) || part == 1);
                if ctx[0] != CMD_COMMIT || ctx[1]&0x00ff_ffff != 1 | (increment<<8)
                    || ctx[3..] != [0;6] || list.programs.len()!=2 {
                    return Err("bad paired MME commit".into());
                }
                waits(&mut thresholds,ctx[1]>>24,ctx[2])?;
                for (cp,bank) in banks.iter_mut().enumerate() {
                    let w = &list.programs[cp][wd];
                    let mut off = 0;
                    while w.get(off+1)==Some(&PKT_MSG_LONG_EB_MB_CTL)
                        || w.get(off+1)==Some(&PKT_MSG_LONG_MB_CTL) {
                        off += 6;
                    }
                    let gate = w.get(..off).ok_or("truncated MME gate")?;
                    Self::control(&mut self.queues[cp],cp,gate)?;
                    registers(bank,&w[off..],wd==0)?;
                    if *bank != descriptor(op,cp as u32,part)? {
                        return Err("encoded MME descriptor mismatch".into());
                    }
                    self.queues[cp].push_back(Action::Work(Work {dispatch,node,part,
                        last:part+1==count,waits:thresholds,increment}));
                }
                wd += 1;
            }
        }
        if wd != list.contexts.len() { return Err("unmatched work descriptors".into()); }
        Ok(())
    }
}

// Exact arithmetic fixture. Every column of B selects one input, as in a
// rectangular identity, so no rounding or summation convention is assumed. Wider reductions also check the
// partial and final descriptor pair above. Refuse all other arithmetic.
pub(super) fn execute(graph: &ExchangeGraph<'_>, id: usize, memory: ExchangeMemory,
    buf: &mut [u8], resident: &mut [(Span,Vec<u8>)]) -> Result<()> {
    let op = &graph.nodes[id].op;
    if let Operation::Tpc(t) = op {
        if let Some(reduce) = crate::tpc::native::reduce::FixedOrderReduce::identify(&t.digest) {
            let len = t.views[0].span.bytes() as usize;
            let mut inputs = Vec::with_capacity(reduce.inputs);
            for view in &t.views[..reduce.inputs] {
                inputs.push(mapped(memory, buf, resident, view.span, len)?.to_vec());
            }
            let refs: Vec<&[u8]> = inputs.iter().map(Vec::as_slice).collect();
            let sum = reduce.eval_shards(&refs)?;
            let dst = t.views[reduce.inputs].span;
            mapped(memory, buf, resident, dst, len)?.copy_from_slice(&sum);
            return Ok(());
        }
        let [src,dst] = [t.views[0].span,t.views[1].span];
        let len = src.bytes() as usize;
        let mut payload = mapped(memory,buf,resident,src,len)?.to_vec();
        if let [mask,bias] = *t.scalars() {
            for w in payload.chunks_exact_mut(4) {
                let x = u32::from_le_bytes(w.try_into().unwrap());
                w.copy_from_slice(&(x^mask).wrapping_add(bias).to_le_bytes());
            }
        }
        mapped(memory,buf,resident,dst,len)?.copy_from_slice(&payload);
        return Ok(());
    }
    let (shape, count, width, store) = match op {
        Operation::Gemm(g) if g.input()==Input::Bf16 && g.b_layout()==BLayout::Kn =>
            (g.dimensions(),1,2,2),
        Operation::Fp32(g) if g.input()==Input::Bf16 && g.b_layout()==BLayout::Kn =>
            (g.dimensions(),1,2,4),
        Operation::DenseF32(g) if g.selection().is_none() && !g.transposes_a() && g.b_layout()==BLayout::Kn =>
            (g.dimensions(),g.count() as usize,4,4),
        Operation::Reduction(r) => (r.dimensions(),1,2,if r.stores_fp32() {4} else {2}),
        _ => return Err("model requires stock dense Kn identity products".into()),
    };
    let [m,k,n] = shape.map(|v| v as usize);
    let views = accesses(op,&graph.buffers)?;
    let [a,b,c] = views.as_slice() else { return Err("expected three dense matrices".into()); };
    if !a.dense || !b.dense || !c.dense || n>k { return Err("non-dense identity product".into()); }
    let input = mapped(memory,buf,resident,a.span,count*m*k*width)?.to_vec();
    let selector = mapped(memory,buf,resident,b.span,count*k*n*width)?;
    let one = &1f32.to_le_bytes()[4-width..];
    let mut columns = vec![None;count*n];
    for (i,v) in selector.chunks_exact(width).enumerate() {
        if v.iter().all(|&x| x==0) { continue; }
        let column = &mut columns[i/(k*n)*n + i%n];
        if v != one || column.replace((i/n)%k).is_some() { return Err("model requires one unit per column of B".into()); }
    }
    let columns = columns.into_iter().collect::<Option<Vec<usize>>>().ok_or("model requires one unit per column of B")?;
    let out = mapped(memory,buf,resident,c.span,count*m*n*store)?;
    for (row,(src,dst)) in input.chunks_exact(k*width).zip(out.chunks_exact_mut(n*store)).enumerate() {
        for (&from,y) in columns[row/m*n..].iter().zip(dst.chunks_exact_mut(store)) {
            // A wider FP32 store keeps the BF16 value in its upper half.
            y.fill(0);
            y[store-width..].copy_from_slice(&src[from*width..][..width]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packets::dag::{ExchangeStepSpec, Node};
    use g2cf_mme_desc::{Bf16Matrix, DenseF32Batch, Fp32Gemm, Fp32Matrix, Gemm, PairedReduction};

    #[derive(Clone,Copy)]
    enum Kind { Bf, FloatStore, Dense, Reduction }

    fn product(kind: Kind, a: Span, b: Span, c: Span) -> Operation {
        let bf = |s: Span, pitch| Bf16Matrix::new(s.address(),s.bytes(),pitch);
        let float = |s: Span| Fp32Matrix::new(s.address(),s.bytes(),64);
        let m = a.bytes() as u32 / 128;
        match kind {
            Kind::Bf => Operation::Gemm(Gemm::bf16(m,64,64,bf(a,64),bf(b,64),bf(c,64)).unwrap()),
            Kind::FloatStore => Operation::Fp32(Fp32Gemm::new(m,64,64,BLayout::Kn,
                bf(a,64),bf(b,64),float(c)).unwrap()),
            Kind::Dense => Operation::DenseF32(DenseF32Batch::new(1,[64;3],BLayout::Kn,
                float(a),float(b),float(c)).unwrap()),
            Kind::Reduction => Operation::Reduction(PairedReduction::bf16(Gemm::bf16(
                a.bytes() as u32 / 8192,4096,2048,bf(a,4096),bf(b,2048),bf(c,2048)).unwrap()).unwrap()),
        }
    }

    #[test]
    fn stock_mme_producers_and_readers_on_both_routes() -> Result<()> {
        for kind in [Kind::Bf,Kind::FloatStore,Kind::Dense,Kind::Reduction] {
            let (input,wire,output,n,k,width) = match kind {
                Kind::Bf => (8192,8192,8192,64,64,2),
                Kind::FloatStore => (4096,8192,16384,64,64,2),
                Kind::Dense => (16384,16384,16384,64,64,4),
                Kind::Reduction => (16384,8192,4096,2048,4096,2),
            };
            let m = ExchangeMemory::offline(Arena::hbm(0x1001_6000_8000_0000,18<<20)?.backing())?;
            let b = m.hbm.subspan(1<<20,(n*k*width) as u64)?;
            let a = m.hbm.subspan(0,input)?;
            let tx = m.hbm.subspan(16384,wire)?;
            let rx = m.hbm.subspan(32768,wire)?;
            let out = m.hbm.subspan(49152,output)?;
            let step = ExchangeStepSpec::all_gather(vec![tx;2],vec![vec![None,Some(rx)],vec![Some(rx),None]]);
            let plan = ExchangePlan::build(&[0,2],&[step],&[m.dummy_tx;2],&[m.dummy_rx;2],0)?;
            let mut graphs = vec![];
            for card in 0..2 {
                let mut nodes = vec![
                    Node { op:product(kind,a,b,tx), after:vec![] },
                    Node { op:Operation::ExternalSignal(plan.signal_op(card,0)?), after:vec![0] },
                    Node { op:Operation::ExternalWait(plan.wait_op(card,0)?), after:vec![1] },
                    Node { op:product(kind,rx,b,out), after:vec![2] },
                ];
                plan.append_closing_nodes(card,&mut nodes,vec![3])?;
                graphs.push(ExchangeGraph { plan:&plan,nodes,buffers:vec![m.hbm],
                    reuse:vec![], kernels:vec![] });
            }
            for tiled in [false,true] {
                let mut images = vec![vec![0;m.hbm.bytes() as usize];2];
                for (c,image) in images.iter_mut().enumerate() {
                    let value = ((c+1) as f32).to_le_bytes();
                    for x in image[..input as usize].chunks_exact_mut(width) {
                        x.copy_from_slice(&value[4-width..]);
                    }
                    image[16384..65536].fill(0xa5);
                    for j in 0..n {
                        let off = (1<<20)+j*(n+1)*width;
                        image[off..off+width].copy_from_slice(&1f32.to_le_bytes()[4-width..]);
                    }
                }
                ExchangeGraph::replay_stock(&graphs,&[m;2],&mut images,tiled)?;
                for (c,image) in images.iter().enumerate() {
                    let value = ((2-c) as f32).to_le_bytes();
                    let bytes: Vec<_> = match kind {
                        Kind::FloatStore => [vec![0;4],value.to_vec()].concat(),
                        _ => value[4-width..].to_vec(),
                    };
                    assert_eq!(image[49152..49152+output as usize],bytes.repeat(output as usize/bytes.len()));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn mixed_lists_run_independent_work_before_delivery_and_gate_both_readers() -> Result<()> {
        use crate::tpc::{Cache, IndexSpace, Tensor, KERNEL_BYTES};
        let text = Plan { kernel:Pointwise::Bf16Copy, unroll:1 }.emit()?;
        let kernel = Plan { kernel:Pointwise::Bf16Copy, unroll:1 }.authenticate(Kernel::binary(&text)?)?;
        let digest = kernel.digest();
        let m = ExchangeMemory::offline(Arena::hbm(0x1001_6000_8000_0000,2<<20)?.backing())?;
        let command = Arena::hbm(0x1001_6000_5000_0000,COMMAND_STRIDE)?.backing();
        let code = m.hbm.subspan(1<<19,KERNEL_BYTES)?;
        let data = m.hbm.subspan(0,1<<19)?;
        let slot = |i:u64| data.subspan(i*8192,8192).unwrap();
        let tile = |a,b| -> Result<Operation> {
            Ok(Operation::Tpc(kernel.launch(&[data,code],code,
                &[Tensor::dense(slot(a),&[128,32])?,Tensor::dense(slot(b),&[128,32])?],&[],
                IndexSpace{base:[0;5],grid:[1,32,1,1,1],box_size:[1,2,1,1,1],first_tpc:0},Cache::Prefetch)?))
        };
        let mul = |a,c| product(Kind::Bf,slot(a),slot(1),slot(c));
        let step = ExchangeStepSpec::all_gather(vec![slot(3);2],
            vec![vec![None,Some(slot(4))],vec![Some(slot(4)),None]]);
        let plan = ExchangePlan::build(&[0,2],&[step],&[m.dummy_tx;2],&[m.dummy_rx;2],0)?;
        let mut graphs = vec![];
        for card in 0..2 {
            let mut nodes = vec![
                Node {op:tile(0,2)?,after:vec![]},
                Node {op:mul(2,3),after:vec![0]},
                Node {op:Operation::ExternalSignal(plan.signal_op(card,0)?),after:vec![1]},
                Node {op:tile(0,5)?,after:vec![2]},
                Node {op:mul(0,6),after:vec![2]},
                Node {op:Operation::ExternalWait(plan.wait_op(card,0)?),after:vec![2]},
                Node {op:mul(4,7),after:vec![5]},
                Node {op:mul(7,8),after:vec![6]},
                Node {op:tile(8,2)?,after:vec![7]},
                Node {op:tile(4,9)?,after:vec![5]},
            ];
            plan.append_closing_nodes(card,&mut nodes,vec![3,4,8,9])?;
            graphs.push(ExchangeGraph {plan:&plan,nodes,buffers:vec![data],
                reuse:vec![slot(2)],kernels:vec![(code,&kernel)]});
        }
        let mut images = vec![vec![0xa5;1<<20];2];
        for (c,image) in images.iter_mut().enumerate() {
            image[..8192].fill(0x3e+c as u8);
            image[8192..16384].fill(0);
            for i in 0..64 {
                let p = 8192+i*130;
                image[p..p+2].copy_from_slice(&0x3f80u16.to_le_bytes());
            }
        }
        for tiled in [false,true] {
            let graph = &graphs[0];
            let d = graph.compile_in(0,m,command,data,code,tiled)?;
            if tiled {
                assert!((0..d.increments() as usize).any(|i| d.dispatch_nodes(i)==Some(&[6,7,8,9][..])));
            }
            // Run all three physical queues to a fixed point without any NIC
            // delivery. Both independent nodes must have stored their data.
            let mut card = Card::decode(&d,graph,digest)?;
            let mut image = images[0].clone();
            assert!(card.progress(graph,m,&mut image,&mut [])?);
            assert!(!card.progress(graph,m,&mut image,&mut [])?);
            assert!(card.sob[792..801].contains(&1));
            assert!(image[5*8192..7*8192].iter().all(|&x| x==0x3e));
            assert!(image[7*8192..10*8192].iter().all(|&x| x==0xa5));
            assert!(matches!(card.queues[0].front(),Some(Action::Wait(801,_))));
            assert!(matches!(card.queues[1].front(),Some(Action::Fence(1))));
            let mut result = images.clone();
            assert_eq!(ExchangeGraph::replay_stock(&graphs,&[m;2],&mut result,tiled)?,[4;2]);
            for (c,out) in result.iter().enumerate() {
                for index in [2,7,8,9] {
                    assert_eq!(&out[index*8192..(index+1)*8192],&images[1-c][..8192]);
                }
            }
        }
        Ok(())
    }
}
