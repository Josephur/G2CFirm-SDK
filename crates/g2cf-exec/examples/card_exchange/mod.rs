// SPDX-License-Identifier: MIT OR Apache-2.0
//! One TPC copy publishes a shard. One dependent TPC copy consumes every peer.
use g2cf_exec::{
    arena::{Arena, Span}, kernel::Kernel,
    packets::dag::{ExchangePlan, ExchangeStepSpec, Node, Operation},
    runtime::collective::{ExchangeGraph, ExchangeMemory},
    tpc::{Cache, IndexSpace, KERNEL_BYTES, Tensor, native::{Plan, Pointwise}},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn run(modules: &[u8]) -> Result<()> {
    let n = modules.len();
    // Same virtual addresses, distinct card backing. Live callers obtain
    // these spans from ExchangeSession::memory after opening the cards.
    let m = ExchangeMemory::offline_for_cards(
        Arena::hbm(0x1001_6000_8000_0000, 2 << 20)?.backing(), n)?;
    let mut hbm = Arena::hbm(m.hbm.address(), m.hbm.bytes())?;
    let code = hbm.persistent(KERNEL_BYTES, KERNEL_BYTES)?;
    let input = hbm.persistent(4096, 128)?;
    let tx = hbm.persistent(4096, 128)?;
    let rx = hbm.persistent((n-1) as u64 * 4096, 128)?;
    let output = hbm.persistent(rx.bytes(), 128)?;
    let mut dest = vec![vec![None; n]; n];
    for (dst, row) in dest.iter_mut().enumerate() {
        for (slot, src) in (0..n).filter(|&i| i != dst).enumerate() {
            row[src] = Some(rx.subspan(slot as u64 * 4096, 4096)?);
        }
    }
    let step = ExchangeStepSpec::all_gather(vec![tx; n], dest);
    let plan = ExchangePlan::build(modules, &[step], &vec![m.dummy_tx;n], &vec![m.dummy_rx;n], 0)?;
    let copy = Plan {kernel: Pointwise::Bf16Copy, unroll: 1};
    let text = copy.emit()?;
    let kernel = copy.authenticate(Kernel::binary(&text)?)?;
    let tile = |from: Span, to: Span| -> Result<Operation> {
        let rows = (from.bytes()/256) as u32;
        Ok(Operation::Tpc(kernel.launch(&[from,to,code], code,
            &[Tensor::dense(from,&[128,rows])?, Tensor::dense(to,&[128,rows])?], &[],
            IndexSpace { base:[0;5], grid:[1,rows,1,1,1],
                box_size:[1,rows.div_ceil(24),1,1,1], first_tpc:0 }, Cache::Prefetch)?))
    };
    let mut graphs = vec![];
    let mut memory = vec![vec![0u8; m.hbm.bytes() as usize]; n];
    let offset = |s: Span| (s.address() - m.hbm.address()) as usize;
    for (c, bytes) in memory.iter_mut().enumerate() {
        bytes[offset(input)..][..4096].fill(c as u8 + 1);
        let mut nodes = vec![
            Node {op: tile(input, tx)?, after: vec![]},
            Node {op: Operation::ExternalSignal(plan.signal_op(c,0)?), after: vec![0]},
            Node {op: Operation::ExternalWait(plan.wait_op(c,0)?), after: vec![1]},
            Node {op: tile(rx, output)?, after: vec![2]},
        ];
        plan.append_closing_nodes(c, &mut nodes, vec![3])?;
        graphs.push(ExchangeGraph {plan: &plan, nodes, buffers: vec![input,tx,rx,output],
            reuse: vec![], kernels: vec![(code,&kernel)]});
    }
    let copies = ExchangeGraph::replay(&graphs, &vec![m;n], &mut memory)?;
    assert_eq!(copies, vec![2;n]);
    for (dst, bytes) in memory.iter().enumerate() {
        for (slot, src) in (0..n).filter(|&i| i != dst).enumerate() {
            assert_eq!(bytes[offset(output)+4096*slot..][..4096], [src as u8 + 1;4096]);
        }
    }
    println!("PASS cards={n} copies={copies:?} all peer shards exact");
    Ok(())
}
