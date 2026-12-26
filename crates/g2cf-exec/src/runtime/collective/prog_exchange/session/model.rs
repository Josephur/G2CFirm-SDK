// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline packet interpreter. MME CPs and the TPC broadcast progress until
//! blocked. Then run ready NIC slots and deliver writes in reverse order.
//! This tests dependencies, addresses and counter arithmetic, not latency.
use super::*;
use crate::{packets::{Group, Completion, dag::Operation}, kernel::Kernel,
    tpc::native::{Plan, Pointwise}};
use g2cf_proto::network::{
    prog::{extract_ring_slot_marker, next_marker},
    sm2::{SM2_BASE_LBW, SM2_MON_ARM_BASE_64, sob_apply_write},
    topology::HLS2_INTERNAL_MASK,
};
use std::collections::VecDeque;

mod compute;

type Words = [u32;32];
enum Action {
    Wait(usize, u16),
    Signal(usize, u32, usize),
    Post(usize),
    Fence(usize),
    Work(compute::Work),
}

#[derive(Default)]
struct Card {
    queues: [VecDeque<Action>; 3],
    fences: [u16;26],
    sob: Vec<u16>,
    copies: usize,
    // One fresh virtual SO set per dispatch. Physical SM2 counters above
    // retain their values across all dispatches in the program.
    virtuals: Vec<[u32;2]>,
}

fn pair(w: &[u32]) -> u64 { u64::from(w[0]) | (u64::from(w[1]) << 32) }

fn monitor(w: u32) -> Result<(usize,u16)> {
    let bit = !(w >> 8) & 255;
    if !bit.is_power_of_two() || w & (1 << 16) != 0 || w >> 17 == 0 {
        return Err("invalid monitor arm".into());
    }
    Ok((((w & 255)*8 + bit.trailing_zeros()) as usize, (w >> 17) as u16))
}

fn sob_id(addr: u64) -> Result<usize> {
    let id = addr.checked_sub(SM2_BASE_64).ok_or("invalid SOB")? / 4;
    if !addr.is_multiple_of(4) || !(512..520).contains(&id) && !(768..832).contains(&id) {
        return Err("outside private SOBs".into());
    }
    Ok(id as usize)
}

fn encoded_sob(w: u32) -> Result<usize> {
    if w & 0x4000_0000 == 0 { return Err("no SOB in WQE".into()); }
    let offset = (w & 0x07ff_ffff).checked_sub(SM2_BASE_LBW & 0x07ff_ffff)
        .ok_or("WQE below SM2")?;
    sob_id(SM2_BASE_64 + u64::from(offset))
}

fn data(span: Span, addr: u64, len: usize) -> Result<std::ops::Range<usize>> {
    let off = addr.checked_sub(span.address()).ok_or("address below backing")?;
    span.subspan(off, len as u64)?;
    Ok(off as usize..off as usize+len)
}

impl Card {
    fn write(&mut self, id: usize, word: u32) -> Result<()> {
        let val = self.sob.get_mut(id).ok_or("SOB index")?;
        *val = sob_apply_write(*val,word).map_err(|e| format!("card reset: SOB {id} {e:?}"))?;
        Ok(())
    }

    fn decode(dag: &Dag, graph: &ExchangeGraph<'_>, copy_digest: [u8;48]) -> Result<Self> {
        let mut card = Self {sob: vec![0; 2048], ..Self::default()};
        let cg = Completion {index:1, tdr:true, force_order_inc:1};
        dag.enqueue(Ccb::new(0,256,64)?,1,cg,[4,24],128)?.finish()?;
        card.virtuals.resize(dag.increments() as usize, [0;2]);
        for i in 0..dag.increments() as usize {
            for list in dag.exchange_lists(i)? {
                if !list.contexts.is_empty() {
                    card.compute(dag, graph, i, list, copy_digest)?;
                    continue;
                }
                for (cp, lane) in list.programs.iter().enumerate() {
                    let w = &lane[0];
                    if list.group == Group::Tpc {
                        if w.len() != 4 || w[1] != PKT_MSG_LONG_EB_MB_CTL { return Err("TPC signal".into()); }
                        card.queues[2].push_back(Action::Signal(sob_id(pair(&w[2..]))?, w[0],24));
                    } else if list.programs.len() == 1 {
                        if w.len() != 4 || w[1] != PKT_MSG_LONG_EB_MB_CTL { return Err("MME signal".into()); }
                        for q in &mut card.queues[..2] {
                            q.push_back(Action::Signal(sob_id(pair(&w[2..]))?, w[0],1));
                        }
                    } else {
                        Self::control(&mut card.queues[cp], cp, w)?;
                    }
                }
            }
        }
        Ok(card)
    }

    fn control(q: &mut VecDeque<Action>, cp: usize, mut rest: &[u32]) -> Result<()> {
        while !rest.is_empty() {
            if rest.starts_with(&qman_nop()) { rest = &rest[2..]; continue; }
            if rest.starts_with(&qman_fence3()) {
                q.push_back(Action::Fence(cp));
                rest = &rest[2..];
                continue;
            }
            let msg = rest.get(..4).ok_or("truncated MSG_LONG")?;
            rest = &rest[4..];
            if matches!(msg[1],PKT_TS_MB_CTL|PKT_TS_EB_MB_CTL) { continue; }
            if !matches!(msg[1],PKT_MSG_LONG_MB_CTL|PKT_MSG_LONG_EB_MB_CTL) {
                return Err("invalid MSG_LONG".into());
            }
            let addr = pair(&msg[2..]);
            if addr == SM2_MON_ARM_BASE_64 + 4*(640+cp as u64) {
                if !rest.starts_with(&qman_fence3()) { return Err("missing monitor fence".into()); }
                let (id,target) = monitor(msg[0])?;
                q.push_back(Action::Wait(id,target));
                rest = &rest[2..];
            } else if let Ok(id) = sob_id(addr) {
                q.push_back(Action::Signal(id,msg[0],1));
            } else {
                let rank = (0..26).find(|&r| {
                    let (group,index) = if r < 2 { (Group::Mme,r) } else { (Group::Tpc,r-2) };
                    addr == Dag::exchange_fence(group,index)
                }).ok_or("unknown fence target")?;
                if msg[0] != 1 { return Err("invalid fence payload".into()); }
                q.push_back(Action::Post(rank as usize));
            }
        }
        Ok(())
    }

    fn progress(&mut self, graph: &ExchangeGraph<'_>, memory: ExchangeMemory, buf: &mut [u8],
        resident: &mut [(Span,Vec<u8>)]) -> Result<bool> {
        let mut changed = false;
        loop {
            let mut moved = false;
            for actor in 0..3 {
                let Some(action) = self.queues[actor].front() else { continue };
                match *action {
                    Action::Wait(id,n) if self.sob[id] < n => continue,
                    Action::Wait(..) => {}
                    Action::Signal(id,w,n) => for _ in 0..n { self.write(id,w)?; },
                    Action::Post(rank) => self.fences[rank] += 1,
                    Action::Fence(rank) if self.fences[rank] == 0 => continue,
                    Action::Fence(rank) => self.fences[rank] -= 1,
                    Action::Work(w) => {
                        let counts = &mut self.virtuals[w.dispatch];
                        if w.waits.iter().zip(counts.iter()).any(|(want,got)| want > got) { continue; }
                        let lane = if actor == 2 {
                            self.copies += 1;
                            1
                        } else {
                            // Commit only when both CPs have cleared their
                            // own gates and supplied this descriptor pair.
                            if actor != 0 || !matches!(self.queues[1].front(),
                                Some(Action::Work(other)) if *other == w) { continue; }
                            self.queues[1].pop_front();
                            0
                        };
                        if w.last {
                            compute::execute(graph,w.node,memory,buf,resident)?;
                        }
                        counts[lane] += w.increment;
                    }
                }
                self.queues[actor].pop_front();
                moved = true;
            }
            if !moved { return Ok(changed); }
            changed = true;
        }
    }
}

// Materialize only the ranges the TPCs touch. Wire accesses below still
// resolve exclusively against the NIC lease, even when an ordinary data
// segment shares the same low address bits.
fn mapped<'a>(memory: ExchangeMemory, buf: &'a mut [u8],
    resident: &'a mut [(Span,Vec<u8>)], span: Span, len: usize) -> Result<&'a mut [u8]> {
    if memory.hbm.contains(span) {
        return Ok(&mut buf[data(memory.hbm,span.address(),len)?]);
    }
    let (range,bytes) = resident.iter_mut().find(|(b,_)| b.contains(span))
        .ok_or("missing resident model range")?;
    if range.bytes() != bytes.len() as u64 { return Err("model range length mismatch".into()); }
    Ok(&mut bytes[data(*range,span.address(),len)?])
}

struct Link {
    port: PlanPort,
    slots: VecDeque<Words>,
}

fn encode(plan: &ExchangePlan, memory: &[ExchangeMemory], port: PlanPort) -> Result<Link> {
    let src = memory[port.src_card];
    let dst = memory[port.dst_card];
    let hw = u32::from(port.link.local_port);
    let pool = src.hbm.address()-PREFIX;
    let remote = dst.hbm.address()-PREFIX;
    let owner = n::Owner {
        cookie: 1, role: n::NIC_UP, arc:45+hw,
        rank:(HLS2_INTERNAL_MASK & ((1<<hw)-1)).count_ones(),
        engines:HLS2_INTERNAL_MASK.count_ones(), queue_mask:3, up_ports:HLS2_INTERNAL_MASK,
        slot:hw, qpn:100, peer:u32::from(plan.modules()[port.dst_card]),
        pool_lo:pool as u32, pool_hi:(pool>>32) as u32, pool_bytes:u32::try_from(src.hbm.bytes()+PREFIX)?,
        sob_lbw:SM2_BASE_LBW + 4*(NET_SOB_BASE+NET_TRIG_OFFSET), sob_count:40,
        ..Default::default()
    };
    let lease = WtdLease {
        magic:WTD_MAGIC, abi:n::ABI, cookie:1, local_ack_sob:local_ack_sob_for_port(hw),
        remote_pool_lo:remote as u32, remote_pool_hi:(remote>>32) as u32,
        remote_pool_bytes:u32::try_from(dst.hbm.bytes()+PREFIX)?,
        local_sram_lo:src.sram.address() as u32, local_sram_bytes:src.sram.bytes() as u32,
        remote_sram_lo:dst.sram.address() as u32, remote_sram_bytes:dst.sram.bytes() as u32,
        remote_sob_lbw:PROG_ARR0_LBW, remote_sob_count:2, peer_module:owner.peer,
        peer_port:u32::from(port.link.remote_port), wq_size:DEFAULT_WQ_SIZE,
        timeout_polls:WTD_MAX_TIMEOUT, ..Default::default()
    };
    let trig = trig_base_for_lane(u32::from(port.sub_nic)).unwrap();
    let (table,_) = plan.build_port_descs(port.src_card,port.dst_card,port.sub_nic)?;
    validate_desc_table(&owner,&lease,trig,&table).map_err(|e| format!("table: {e:?}"))?;
    let mut slots = VecDeque::new();
    let mut token = 0;
    for (i, desc) in table.iter().enumerate() {
        token = next_marker(token);
        let slot = i as u32 % 8;
        let (w,len) = desc.slot_program(&owner,&lease,NET_MON_BASE+hw,trig,100,
            i as u32 % DEFAULT_WQ_SIZE,slot,token).map_err(|e| format!("slot: {e:?}"))?;
        if len != 32 || extract_ring_slot_marker(&w,slot) != Some(token)
            || w[2] != (SM2_MON_ARM_BASE_64 + 4*u64::from(NET_MON_BASE+hw)) as u32
            || w[4..6] != [0xc001_0001,0x8800_0000] || w[7] != 0x82fa_0000
            || w[19] != 0x82fa_4000 || w[20] != w[21] || w[26] != 100 {
            return Err("invalid NIC ring slot".into());
        }
        slots.push_back(w);
    }
    Ok(Link {port,slots})
}

impl ExchangeGraph<'_> {
    /// Run the encoded compute lists, 24-rank TPC fences and NIC slots offline.
    /// Supply one byte vector per application HBM arena, starting at offset 0.
    /// Models dense native BF16 copy (unroll 1), HBM transfers, short SOBs
    /// and packed Kn products with a right identity matrix. Checks the full
    /// descriptors on both MME ranks. Evaluates a product on its last tile.
    /// Use finite, normal inputs for exact identity arithmetic.
    /// Reverses ready deliveries, including exchange 1 before 0 in a pair.
    /// Returns the number of TPC copies completed on each card.
    pub fn replay(graphs: &[Self], memory: &[ExchangeMemory], data: &mut [Vec<u8>]) -> Result<Vec<usize>> {
        Self::replay_stock(graphs,memory,data,false)
    }

    /// As [Self::replay], decoding stock tiled lists, including their virtual
    /// waits, paired MME descriptors and ordered scratch reuse.
    pub fn replay_tiled(graphs: &[Self], memory: &[ExchangeMemory], data: &mut [Vec<u8>]) -> Result<Vec<usize>> {
        Self::replay_stock(graphs,memory,data,true)
    }

    fn replay_stock(graphs: &[Self], memory: &[ExchangeMemory], data: &mut [Vec<u8>], tiled: bool)
        -> Result<Vec<usize>> {
        let commands = Arena::hbm(0x1001_6000_5000_0000, COMMAND_STRIDE)?.backing();
        let dags = graphs.iter().enumerate().map(|(c,g)| {
            let m = *memory.get(c).ok_or("no card memory")?;
            g.compile_in(c,m,commands,m.hbm,m.hbm,tiled)
        }).collect::<Result<Vec<_>>>()?;
        Self::replay_bound(graphs, memory, data, &dags, &mut vec![vec![];graphs.len()])
    }

    pub(in crate::runtime) fn replay_bound(graphs: &[Self], memory: &[ExchangeMemory],
        data: &mut [Vec<u8>], dags: &[Dag], resident: &mut [Vec<(Span,Vec<u8>)>]) -> Result<Vec<usize>> {
        let plan = graphs.first().ok_or("no cards")?.plan;
        if graphs.len() != dags.len() || graphs.len() != resident.len()
            || !(2..=4).contains(&graphs.len()) || graphs.len() != memory.len()
            || graphs.len() != plan.card_count() || graphs.len() != data.len()
            || memory.iter().zip(data.iter()).any(|(m,b)| m.hbm.bytes() != b.len() as u64)
        { return Err("invalid model memory".into()); }
        verify_matching_schedule_digests(&graphs.iter().map(|g| g.plan.schedule_digest()).collect::<Vec<_>>())?;
        let text = Plan {kernel:Pointwise::Bf16Copy, unroll:1}.emit()?;
        let digest = g2cf_proto::crypto::sha384(Kernel::binary(&text)?.text());
        let mut cards = vec![];
        let mut expected = vec![];
        for (c,graph) in graphs.iter().enumerate() {
            graph.validate(c,memory[c])?;
            let dag = &dags[c];
            cards.push(Card::decode(dag,graph,digest)?);
            expected.push(dag.counters());
            validate_cross_step_receive_reuse(&[ProgramBoundarySpans::from_dag_nodes(
                &graph.nodes, &graph.buffers, graph.plan.inter_step_barrier())?])?;
        }
        let mut links = plan.ports().iter().filter(|p| p.active_exchanges != 0)
            .map(|p| encode(plan,memory,*p)).collect::<Result<Vec<_>>>()?;
        loop {
            let mut progress = false;
            for (c,card) in cards.iter_mut().enumerate() {
                progress |= card.progress(&graphs[c], memory[c], &mut data[c], &mut resident[c])?;
            }
            let mut ready = vec![];
            for link in &mut links {
                while let Some(w) = link.slots.front() {
                    let (id,threshold) = monitor(w[0])?;
                    if cards[link.port.src_card].sob[id] < threshold { break; }
                    ready.push((link.port,link.slots.pop_front().unwrap()));
                }
            }
            if ready.is_empty() && !progress { break; }
            // Deliver the second bank first for a paired launch, with reversed peer order.
            ready.sort_by_key(|(_,w)| w[17]);
            for (port,w) in ready.into_iter().rev() {
                let (src,dst) = (port.src_card,port.dst_card);
                let len = w[20] as usize;
                let from = pair(&w[12..]);
                let to = pair(&w[14..]);
                if from == memory[src].dummy_tx.address() {
                    let _ = self::data(memory[dst].dummy_rx,to,len)?;
                } else {
                    let r = self::data(memory[src].hbm,from,len)?;
                    let out = self::data(memory[dst].hbm,to,len)?;
                    let payload = data[src][r].to_vec();
                    data[dst][out].copy_from_slice(&payload);
                }
                cards[dst].write(encoded_sob(w[17])?,w[16])?;
                if w[8] >> 31 != 0 { cards[src].write(encoded_sob(w[9])?, SOB_ADD_ONE)?; }
            }
        }
        for link in links {
            let p = link.port;
            if !link.slots.is_empty() || u32::from(cards[p.src_card].sob[768+p.link.local_port as usize]) != p.expected_local_acks {
                return Err("missing sends or ACKs".into());
            }
        }
        let triggers = residual_triggers(plan).map(|n| n as u16);
        for (c,card) in cards.iter().enumerate() {
            if card.queues.iter().any(|q| !q.is_empty()) || card.fences != [0;26]
                || card.sob[792..801] != triggers || card.sob[801..803] != [0,0] || card.sob[512..514] != expected[c].map(|n| n as u16) {
                return Err(format!("card {c} stalled or residual counters").into());
            }
        }
        Ok(cards.iter().map(|c| c.copies).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packets::dag::ExchangeStepSpec;

    #[test]
    fn replay_odd_even_sparse_and_paired() -> Result<()> {
        for (n,steps,paired) in [(2,1,false),(4,2,true),(3,17,false),(4,512,false)] {
            let modules: Vec<_> = (0..n as u8).collect();
            let m = ExchangeMemory::offline(Arena::hbm(0x1001_6000_ffe0_0000, 4 << 20)?.backing())?;
            let mut data = vec![vec![0; m.hbm.bytes() as usize];n];
            let mut specs = vec![];
            for k in 0..steps {
                let mut rx = vec![vec![None;n];n];
                let mut tx = vec![None;n];
                for (src, image) in data.iter_mut().enumerate() {
                    if k%7 == 0 && src == 1 { continue; }
                    let offset = k * 256;
                    image[offset..][..256].fill((k+src+1) as u8);
                    tx[src] = Some(m.hbm.subspan(offset as u64,256)?);
                    for (dst,row) in rx.iter_mut().enumerate() {
                        if dst != src {
                            row[src] = Some(m.hbm.subspan((1<<20)+((k*n+src)*256) as u64,256)?);
                        }
                    }
                }
                specs.push(ExchangeStepSpec::all_gather_uneven(tx,rx)
                    .with_active_lanes(if k%3==0 {7} else {1<<(k%3)}));
            }
            let mut plan = ExchangePlan::build(&modules,&specs,&vec![m.dummy_tx;n],&vec![m.dummy_rx;n],0)?;
            if paired { plan = plan.with_two_in_flight()?; }
            let mut graphs = vec![];
            for c in 0..n {
                let mut nodes = vec![];
                for k in 0..steps {
                    nodes.push(Node {op:Operation::ExternalSignal(plan.signal_op(c,k)?),
                        after:(2*k).checked_sub(1).into_iter().collect()});
                    nodes.push(Node {op:Operation::ExternalWait(plan.wait_op(c,k)?),after:vec![2*k]});
                }
                if paired {
                    nodes[2].after = vec![0];
                    nodes[1].after = vec![2];
                    nodes[3].after = vec![1];
                }
                plan.append_closing_nodes(c,&mut nodes,vec![2*steps-1])?;
                graphs.push(ExchangeGraph {plan:&plan,nodes,buffers:vec![m.hbm],reuse:vec![],kernels:vec![]});
            }
            ExchangeGraph::replay(&graphs,&vec![m;n],&mut data)?;
            for (dst, image) in data.iter().enumerate() {
                for (k, step) in plan.steps().iter().enumerate() {
                    for (src, rx) in step.recv_spans[dst].iter().enumerate() {
                        if let Some(r) = rx {
                            let start = (r.address()-m.hbm.address()) as usize;
                            assert_eq!(image[start..][..256],[(k+src+1) as u8;256]);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn large_stripes_cross_four_gib_and_fit_one_registration() -> Result<()> {
        let m = ExchangeMemory::offline(Arena::hbm(0x1001_6000_ffc0_0000, 2 << 30)?.backing())?;
        let mut steps = vec![];
        for k in 0..60 {
            let size = [8,2,5,4][k as usize%4] << 20;
            let tx = m.hbm.subspan(k<<23,size)?;
            let rx = m.hbm.subspan((512<<20)+(k<<23),size)?;
            steps.push(ExchangeStepSpec::all_gather(vec![tx;2],vec![vec![None,Some(rx)],vec![Some(rx),None]]));
        }
        let plan = ExchangePlan::build(&[0,1],&steps,&[m.dummy_tx;2],&[m.dummy_rx;2],0)?;
        for p in plan.ports() {
            let link = encode(&plan,&[m;2],*p)?;
            assert_eq!(link.slots.len(),60);
            assert_eq!(p.expected_local_acks,4);
            if p.sub_nic == 2 { assert_eq!(link.slots[0][13],0x1001_6001); }
        }
        let mut bad = steps[0].clone();
        bad.send_spans[0] = Some(m.hbm.subspan(0,(8<<20)+16)?);
        assert!(ExchangePlan::build(&[0,1],&[bad],&[m.dummy_tx;2],&[m.dummy_rx;2],0).is_err());
        Ok(())
    }
}
