// SPDX-License-Identifier: MIT OR Apache-2.0
//! The same resident binder and tiled policy as prepare_exchange_reusing.
//! Only the NIC buffers and tile data live in HBM. Both scratch slots
//! are ordinary, independently allocated resident SRAM buffers.
use super::*;
use crate::packets::{PacketError,dag::ExchangeError};
use g2cf_mme_desc::{Bf16Matrix,Gemm};

const TILE: u64 = 64 * 64 * 2;

fn copy(binder: &DagBinder<'_>, staged: StagedKernel, kernel: &Authenticated<'_>,
    from: Span, to: Span) -> Result<Operation> {
    let rows = u32::try_from(from.bytes()/256)?;
    Ok(Operation::Tpc(binder.tpc_launch(staged,kernel,
        &[Tensor::dense(from,&[128,rows])?,Tensor::dense(to,&[128,rows])?],&[],
        IndexSpace {base:[0;5],grid:[1,rows,1,1,1],box_size:[1,2,1,1,1],first_tpc:0},
        Cache::Prefetch)?))
}

// Each wave carries different normal BF16 values, including within a tile.
fn pattern(card: usize, step: usize, wave: usize) -> Vec<u8> {
    let tag = (card*2+step)*3+wave;
    (0..TILE as usize/2).flat_map(|i|
        (0x3c00 + (tag*128 + i%128) as u16).to_le_bytes()).collect()
}

#[test]
fn resident_sram_waves_across_tiled_exchanges() -> Result<()> {
    let plan_copy = Plan {kernel:Pointwise::Bf16Copy,unroll:1};
    let text = plan_copy.emit()?;
    let kernel = plan_copy.authenticate(Kernel::binary(&text)?)?;
    let allocation = span(0x4000_0000,2<<20);
    let m = ExchangeMemory::offline(allocation)?;
    // Per step: three inputs, send and two local results, then one
    // receive and one processed result per possible source module.
    let tile = |k:usize,i:usize| m.hbm.subspan((1+16*k+i) as u64*TILE,TILE).unwrap();
    let identity = m.hbm.subspan(0,TILE)?;
    for n in [2usize,4] {
        let modules: Vec<_> = (0..n as u8).collect();
        let steps: Vec<_> = (0..2).map(|k| {
            let recv = (0..n).map(|dst| (0..n).map(|src|
                (src!=dst).then(|| tile(k,6+src))).collect()).collect();
            ExchangeStepSpec::all_gather(vec![tile(k,3);n],recv)
        }).collect();
        let plan = ExchangePlan::build(&modules,&steps,&vec![m.dummy_tx;n],&vec![m.dummy_rx;n],0)?;
        let mut graphs = vec![];
        let mut dags = vec![];
        let mut resident = vec![];
        let mut images = vec![vec![0xa5;m.hbm.bytes() as usize];n];
        for (card,image) in images.iter_mut().enumerate() {
            image[..TILE as usize].fill(0);
            for i in 0..64 {
                image[130*i..][..2].copy_from_slice(&0x3f80u16.to_le_bytes());
            }
            let (mut s,pool,shared,tables) = state()?;
            s.add_exchange_storage(allocation,tables,shared,ExchangeScale::Standard,false)?;
            let a = s.alloc_data(Memory::Sram,TILE,128)?.span;
            let b = s.alloc_data(Memory::Sram,TILE,128)?.span;
            let reuse = vec![a,b];
            assert!(Span::disjoint(&reuse) && reuse.iter().all(|r| m.sram.contains(*r)));
            let (window,limit) = s.shared.peek_code()?;
            let staged = s.commit_staged_kernel(window,limit,&kernel)?;
            let binder = DagBinder {state:&s};
            let mat = |s:Span| Bf16Matrix::new(s.address(),s.bytes(),64);
            let gemm = Gemm::bf16(64,64,64,mat(a),mat(identity),mat(b)).unwrap();
            let mut previous = None;
            let mut wave = |nodes:&mut Vec<Node>,src,dst,gate:Option<usize>| -> Result<usize> {
                let start = nodes.len();
                // A was read by the previous product and B by its final copy.
                // Only these WAR edges and control gates are supplied by hand.
                let mut after: Vec<_> = previous.into_iter().collect();
                after.extend(gate);
                nodes.push(Node {op:copy(&binder,staged,&kernel,src,a)?,after});
                nodes.push(Node {op:Operation::Gemm(gemm),
                    after:previous.into_iter().map(|id| id+1).collect()});
                nodes.push(Node {op:copy(&binder,staged,&kernel,b,dst)?,after:vec![]});
                previous = Some(start+1);
                Ok(start)
            };
            let mut nodes = vec![];
            for k in 0..2 {
                for input in 0..3 {
                    let off = (tile(k,input).address()-m.hbm.address()) as usize;
                    image[off..][..TILE as usize].copy_from_slice(&pattern(card,k,input));
                }
                wave(&mut nodes,tile(k,0),tile(k,3),None)?;
                let signal = nodes.len();
                nodes.push(Node {op:Operation::ExternalSignal(plan.signal_op(card,k)?),after:vec![]});
                wave(&mut nodes,tile(k,1),tile(k,4),Some(signal))?;
                let second = wave(&mut nodes,tile(k,2),tile(k,5),None)?;
                nodes.push(Node {op:Operation::ExternalWait(plan.wait_op(card,k)?),after:vec![second+2]});
                if k==0 {
                    // Neither middle wave reads the other's output. Dropping
                    // either explicit WAR edge must fail before compilation.
                    for id in [second,second+1] {
                        let mut bad = nodes.clone();
                        bad[id].after.clear();
                        let err = binder.with_tiled_reuse(bad,&reuse).err().unwrap();
                        assert_eq!(err.downcast_ref::<PacketError>(),Some(&PacketError::Address));
                    }
                }
                for src in (0..n).filter(|&src| src!=card) {
                    wave(&mut nodes,tile(k,6+src),tile(k,10+src),None)?;
                }
            }
            let nodes = binder.with_tiled_reuse(nodes,&reuse)?;
            assert_eq!(nodes[1].after,[0]);
            assert_eq!(nodes[2].after,[1]);
            assert_eq!(nodes[3].after,[2]);
            let graph = ExchangeGraph {plan:&plan,nodes,buffers:s.data_buffers.clone(),reuse,kernels:vec![]};
            graph.validate(card,m)?;
            let (_,commands) = s.shared.find_command_slot(128,false).unwrap();
            let dag = s.compile_exchange(&graph,commands,&pool,ExchangeLayout::Tiled)?;
            assert_eq!(dag.external_exchanges(),2);
            assert!((0..dag.increments() as usize).any(|i| dag.dispatch_nodes(i)==Some(&[0,1,2][..])));
            dags.push(ExchangeGraph::check_limits(dag)?);
            graphs.push(graph);
            resident.push(vec![(a,vec![0xde;TILE as usize]),(b,vec![0xad;TILE as usize])]);
        }
        // replay_bound checks both arrival banks and all fences, then
        // requires zero residual compute and NIC counters after drain.
        let copies = ExchangeGraph::replay_bound(&graphs,&vec![m;n],&mut images,&dags,&mut resident)?;
        assert_eq!(copies,vec![2*2*(3+n-1);n]);
        for (card,image) in images.iter().enumerate() {
            let check = |k,i,expected:Vec<u8>| {
                let off = (tile(k,i).address()-m.hbm.address()) as usize;
                let actual = &image[off..][..TILE as usize];
                assert!(actual==expected,"card {card} step {k} tile {i}");
            };
            for k in 0..2 {
                for input in 0..3 { check(k,3+input,pattern(card,k,input)); }
                for src in (0..n).filter(|&src| src!=card) {
                    check(k,6+src,pattern(src,k,0));
                    check(k,10+src,pattern(src,k,0));
                }
            }
            let last = if card==n-1 {n-2} else {n-1};
            assert!(resident[card].iter().all(|(_,bytes)| *bytes==pattern(last,1,0)));
        }
    }
    Ok(())
}

#[test]
fn resident_sram_wire_aliases_obey_the_next_wait() -> Result<()> {
    let allocation = span(0x4000_0000,2<<20);
    let m = ExchangeMemory::offline(allocation)?;
    let (mut s,pool,shared,tables) = state()?;
    s.add_exchange_storage(allocation,tables,shared,ExchangeScale::Standard,false)?;
    let scratch = s.alloc_data(Memory::Sram,2*TILE,128)?.span;
    let target = scratch.subspan(0,TILE)?;
    // Only the last half of the rewrite overlaps the wire buffer.
    let wire = scratch.subspan(TILE/2,TILE)?;
    let hbm = |i:u64| m.hbm.subspan(i*TILE,TILE).unwrap();
    let step = |tx,rx| ExchangeStepSpec::all_gather(vec![tx;2],
        vec![vec![None,Some(rx)],vec![Some(rx),None]]);
    let plan_copy = Plan {kernel:Pointwise::Bf16Copy,unroll:1};
    let text = plan_copy.emit()?;
    let kernel = plan_copy.authenticate(Kernel::binary(&text)?)?;
    let (window,limit) = s.shared.peek_code()?;
    let staged = s.commit_staged_kernel(window,limit,&kernel)?;
    let binder = DagBinder {state:&s};
    let (_,commands) = s.shared.find_command_slot(128,false).unwrap();
    let compile = |steps: [ExchangeStepSpec;2], paired:bool, after:usize, dst:Span| -> Result<()> {
        let mut plan = ExchangePlan::build(&[0,1],&steps,&[m.dummy_tx;2],&[m.dummy_rx;2],0)?;
        if paired { plan = plan.with_two_in_flight()?; }
        let sig = |k,after| -> Result<Node> {
            Ok(Node {op:Operation::ExternalSignal(plan.signal_op(0,k)?),after})
        };
        let wait = |k,after| -> Result<Node> {
            Ok(Node {op:Operation::ExternalWait(plan.wait_op(0,k)?),after})
        };
        let mut nodes = if paired {
            vec![sig(0,vec![])?,sig(1,vec![0])?,wait(0,vec![1])?,wait(1,vec![2])?]
        } else {
            vec![sig(0,vec![])?,wait(0,vec![0])?,sig(1,vec![1])?,wait(1,vec![2])?]
        };
        let src = hbm(4).subspan(0,dst.bytes())?;
        nodes.push(Node {op:copy(&binder,staged,&kernel,src,dst)?,after:vec![after]});
        let reuse = vec![target];
        let nodes = binder.with_tiled_reuse(nodes,&reuse)?;
        let graph = ExchangeGraph {plan:&plan,nodes,buffers:s.data_buffers.clone(),reuse,kernels:vec![]};
        graph.validate(0,m)?;
        s.compile_exchange(&graph,commands,&pool,ExchangeLayout::Tiled)?;
        Ok(())
    };
    let source = target.subspan(TILE/2,TILE/2)?;
    let small = |i| hbm(i).subspan(0,TILE/2).unwrap();
    let send = |k| [step(if k==0 {source} else {small(0)},small(1)),
        step(if k==1 {source} else {small(2)},small(3))];
    for (k,paired,after) in [(0,false,0),(0,false,1),(0,false,2),(1,false,3),(0,true,3),(1,true,3)] {
        let err = compile(send(k),paired,after,target).unwrap_err();
        assert_eq!(err.downcast_ref::<PacketError>(),Some(&PacketError::Exchange(
            ExchangeError::SendBufferReuseBeforeComplete {exchange_id:k})));
    }
    compile(send(0),false,3,target).expect("wait 1 releases the serial exchange 0 source");
    // A receive destination must stay outside declared scratch, even
    // if this particular tile writes only the adjacent part of the span.
    let recv = |dest| [step(hbm(0),dest),step(hbm(2),hbm(3))];
    let half = scratch.subspan(0,TILE/2)?;
    compile(recv(scratch.subspan(TILE,TILE)?),false,3,half).expect("adjacent receive destination");
    for (dest,dst) in [(wire,half),(target,target)] {
        let err = compile(recv(dest),false,3,dst).unwrap_err();
        assert!(err.to_string().contains("receive destination overlaps"),"{err}");
    }
    // Repeated NIC writes to a dedicated slot are still legal after
    // an intervening signal. It cannot double as compute scratch.
    let steps = [step(hbm(0),target),step(hbm(2),hbm(3)),
        step(hbm(0),target),step(hbm(2),hbm(5))];
    let plan = ExchangePlan::build(&[0,1],&steps,&[m.dummy_tx;2],&[m.dummy_rx;2],0)?;
    let mut nodes = vec![];
    for k in 0..4 {
        nodes.push(Node {op:Operation::ExternalSignal(plan.signal_op(0,k)?),
            after:nodes.len().checked_sub(1).into_iter().collect()});
        nodes.push(Node {op:Operation::ExternalWait(plan.wait_op(0,k)?),after:vec![nodes.len()-1]});
    }
    let reuse = vec![target];
    let nodes = binder.with_tiled_reuse(nodes,&reuse)?;
    let mut graph = ExchangeGraph {plan:&plan,nodes,buffers:s.data_buffers.clone(),reuse,kernels:vec![]};
    graph.validate(0,m)?;
    s.compile_exchange(&graph,commands,&pool,ExchangeLayout::Tiled)?;
    graph.nodes.push(Node {op:copy(&binder,staged,&kernel,hbm(4),target)?,after:vec![7]});
    let err = graph.validate(0,m).unwrap_err();
    assert!(err.to_string().contains("receive destination overlaps"),"{err}");
    Ok(())
}
