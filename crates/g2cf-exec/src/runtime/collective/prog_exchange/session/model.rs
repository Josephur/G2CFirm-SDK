// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline packet interpreter. MME CPs and the TPC broadcast progress until
//! blocked. Then run ready NIC slots and deliver writes in reverse order.
//! This tests dependencies, addresses and counter arithmetic, not latency.
use super::*;
use crate::{packets::{Group, Completion, dag::Operation}, kernel::Kernel,
    tpc::native::{Plan, Pointwise}};
use g2cf_proto::network::{
    prog::{PROG_HBM_SHARED_BASE, extract_ring_slot_marker, next_marker},
    sm2::{SM2_BASE_LBW, SM2_MON_ARM_BASE_64, sob_apply_write},
    topology::HLS2_INTERNAL_MASK,
};
use std::collections::VecDeque;

mod compute;
mod queue;
#[cfg(test)]
pub(in crate::runtime::collective::prog_exchange) use queue::stop_in_window;
mod edma;
mod hw_reduce;
#[cfg(test)]
mod waiter;
mod routed;
#[cfg(test)]
mod collectives;

// Synthetic shared window. Reserve 24 full tables per physical port
// before placing compute commands. An eight-card layout needs 15.75 MiB.
const TABLE_REGION: u64 = ExchangeScale::QualifyFiveToEight.table_bytes();
const _: () = assert!(MAX_PORTS_PER_CARD as u64 * SHARED_TABLE_STRIDE
    * MAX_RESIDENT_PROGRAMS as u64 <= TABLE_REGION);
pub(in crate::runtime::collective::prog_exchange) fn commands(cards: usize) -> Result<Span> {
    let base = 0x1001_6000_0000_0000 + u64::from(PROG_HBM_SHARED_BASE);
    let tables = if cards>4 {TABLE_REGION} else {COMMAND_BASE};
    Ok(Arena::hbm(base+tables,COMMAND_POOL)?.backing())
}

type Words = [u32;32];
enum Action {
    Issued(usize),
    Retire(usize),
    Wait(usize, u16),
    Signal(usize, u32, usize),
    Post(usize),
    Fence(usize),
    Work(compute::Work),
    Copy(Span,Span),
    #[cfg(test)]
    Stamp(u64),
}

#[derive(Default)]
struct Card {
    // MME CP0/1, TPC broadcast and five independent eDMA queues.
    queues: [VecDeque<Action>; 8],
    fences: [u16;26],
    sob: Vec<u16>,
    peak: [u16;5],
    copies: usize,
    #[cfg(test)]
    stalled: Option<usize>,
    #[cfg(test)]
    stamps: Vec<u64>,
    routing: Option<routed::Cursor>,
    stream: Option<queue::Stream>,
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
        let bucket = match id {
            513 => 0, 514 => 1, 768..=791 => 2, 792..=800 => 3, 801..=802 => 4,
            _ => return Ok(()),
        };
        self.peak[bucket] = self.peak[bucket].max(*val);
        Ok(())
    }

    fn decode(dag: &Dag, graph: &ExchangeGraph<'_>, copy_digest: [u8;48]) -> Result<Self> {
        let mut card = Self {sob: vec![0; 2048], ..Self::default()};
        card.routing = dag.compact_plan().map(routed::Cursor::new).transpose()?;
        let cg = Completion {index:1, tdr:true, force_order_inc:1};
        card.stream = queue::Stream::decode(dag,cg)?;
        card.virtuals.resize(dag.increments() as usize, [0;2]);
        for i in 0..dag.increments() as usize {
            let starts = card.queues.each_ref().map(VecDeque::len);
            for list in dag.exchange_lists(i)? {
                if list.group == Group::Edma {
                    card.edma(dag,graph,i,list)?;
                    continue;
                }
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
            if let Some(stream) = &mut card.stream {
                for (q,start) in card.queues.iter_mut().zip(starts) {
                    if q.len()>start {
                        q.insert(start,Action::Issued(i));
                        q.push_back(Action::Retire(i));
                        stream.lanes[i] += 1;
                    }
                }
                if stream.lanes[i]==0 { return Err("empty exchange barrier".into()); }
            }
        }
        Ok(card)
    }

    fn control(q: &mut VecDeque<Action>, cp: usize, mut rest: &[u32]) -> Result<()> {
        while !rest.is_empty() {
            if rest.starts_with(&qman_nop()) { rest = &rest[2..]; continue; }
            if cp < 2 && rest.starts_with(&qman_fence3()) {
                q.push_back(Action::Fence(cp));
                rest = &rest[2..];
                continue;
            }
            let msg = rest.get(..4).ok_or("truncated MSG_LONG")?;
            rest = &rest[4..];
            if matches!(msg[1],PKT_TS_MB_CTL|PKT_TS_EB_MB_CTL) {
                #[cfg(test)]
                q.push_back(Action::Stamp(pair(&msg[2..])));
                continue;
            }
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
                if cp >= 2 { return Err("unexpected eDMA fence post".into()); }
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
            let mut moved = match &mut self.stream {
                Some(stream) => stream.fill()?,
                None => false,
            };
            for actor in 0..self.queues.len() {
                let Some(action) = self.queues[actor].front() else { continue };
                match *action {
                    Action::Issued(i) if !self.stream.as_ref().unwrap().issued(i) => continue,
                    Action::Issued(_) => {}
                    Action::Retire(i) => self.stream.as_mut().unwrap().retire(i)?,
                    Action::Wait(id,n) if self.sob[id] < n => continue,
                    Action::Wait(..) => {}
                    Action::Signal(id,w,n) => for _ in 0..n { self.write(id,w)?; },
                    Action::Post(rank) => self.fences[rank] += 1,
                    Action::Fence(rank) if self.fences[rank] == 0 => continue,
                    Action::Fence(rank) => self.fences[rank] -= 1,
                    #[cfg(test)]
                    Action::Stamp(addr) => self.stamps.push(addr),
                    Action::Copy(src,dst) => {
                        let len = src.bytes() as usize;
                        let bytes = mapped(memory,buf,resident,src,len)?.to_vec();
                        mapped(memory,buf,resident,dst,len)?.copy_from_slice(&bytes);
                    }
                    Action::Work(w) => {
                        #[cfg(test)]
                        if self.stalled==Some(w.node) { continue; }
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
                        let routed = if lane == 0 && let Some(cursor) = &mut self.routing {
                            cursor.issue(&graph.nodes[w.node].op,w.part,memory,buf,resident)?
                        } else { false };
                        if w.last && !routed {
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

// Stall the actual TPC work after the 24 relay fences. A synthetic final
// arrival must advance CP0 through the timestamp without the copy retiring.
#[cfg(test)]
pub(in crate::runtime::collective::prog_exchange) fn stalled_copy(
    graph: &ExchangeGraph<'_>, m: ExchangeMemory, ticks: Span, digest: [u8;48],
    image: &mut [u8], steps: usize,
) -> Result<()> {
    let cmd = Arena::hbm(0x1001_6000_5000_0000,COMMAND_STRIDE)?.backing();
    let dag = graph.compile(0,m,cmd)?;
    super::trace::preflight(&dag,steps,false)?;
    super::trace::preflight(&dag,steps,true)?;
    let copies = (0..dag.increments() as usize).filter(|&i| {
        let lists = dag.exchange_lists(i).unwrap();
        lists.len()==2 && lists[0].group==Group::Tpc && lists[1].group==Group::Mme
    }).collect::<Vec<_>>();
    let size = (dag.worker_pages()+2*steps) as u64*4096;
    let scratch = Arena::hbm(0x1001_6000_5300_0000,size)?.backing();
    let (marked,slots) = dag.arrival_markers(scratch,&copies)?;
    let control = &slots[slots.len()-2*steps..];
    for (i,slot) in control.iter().enumerate() {
        let old = dag.traced_mme_list(slot.dispatch)?;
        let new = marked.traced_mme_list(slot.dispatch)?;
        let w = &new.programs[0][0];
        let cut = if i%2==0 {54} else {6};
        let off = scratch.address()+slot.offset as u64;
        assert_eq!(pair(&w[2..]),off);
        assert_eq!(pair(&w[cut+6..]),off+128);
        assert_eq!([&w[4..cut+4],&w[cut+8..]].concat(),old.programs[0][0]);
        assert_eq!(&new.programs[1][0][..old.programs[1][0].len()],old.programs[1][0]);
        if i%2!=0 {
            let mut cp = Card {sob:vec![0;2048],..Default::default()};
            Card::control(&mut cp.queues[0],0,w)?;
            let (id,target) = monitor(w[4])?;
            assert_eq!(id,512);
            cp.write(id,sob_set(target).unwrap())?;
            cp.progress(graph,m,image,&mut [])?;
            assert_eq!(cp.stamps,[off,off+128]);
            let bank = 801+(i/2)%2;
            for count in 1..=3 {
                cp.write(bank,SOB_ADD_ONE)?;
                cp.progress(graph,m,image,&mut [])?;
                assert_eq!(cp.stamps.len(),if count==3 {3} else {2});
            }
            assert_eq!(cp.stamps[2],ticks.address()+256*(i/2) as u64+128);
            assert_eq!(cp.sob[bank],0);
        }
    }
    let cg = Completion {index:1,tdr:true,force_order_inc:1};
    let ccb = dag.enqueue(Ccb::new(0,256,64)?,1,cg,[4,24],128)?.finish()?;
    // ALLOC_BARRIER_V2. One credit covers TPC (24), MME (4), predecessor
    // (1). No B2B bypass bit. The copy and wait cannot fence one another.
    let header = 6 | (1<<5) | (29<<9) | (3<<23) | (2<<28);
    assert_eq!(ccb.windows(3).filter(|w| *w==[header,Group::Tpc as u32,0]).count(),steps);
    let mut card = Card::decode(&dag,graph,digest)?;
    card.stalled = Some(2); // producer, signal, copy, wait, reader
    assert!(card.progress(graph,m,image,&mut [])?);
    assert!(matches!(card.queues[2].front(),Some(Action::Work(w)) if w.node==2));
    assert!(matches!(card.queues[0].front(),Some(Action::Wait(801,3))));
    for _ in 0..3 {
        assert_eq!(card.stamps,[ticks.address()]);
        card.write(801,g2cf_proto::network::sm2::SOB_ADD_ONE)?;
        card.progress(graph,m,image,&mut [])?;
    }
    assert_eq!(card.stamps,[ticks.address(),ticks.address()+128]);
    assert_eq!(card.sob[801],0);
    assert_eq!(card.copies,1);
    Ok(())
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

// Retain queue cursors across slot changes. Only the drained SM2 pools
// return to zero. The next wire descriptor continues at the old QP index.
#[derive(Default)]
pub(in crate::runtime::collective::prog_exchange) struct History {
    ports: BTreeMap<(usize,u8),Cursor>,
    pub(in crate::runtime::collective::prog_exchange) peak: [u16;5],
}

#[derive(Clone,Copy,Default)]
struct Cursor {
    pulses: u64,
    marker: u32,
    wqe: u32,
}

impl History {
    pub(in crate::runtime::collective::prog_exchange) fn audit(&self, ports: usize, total: u32) -> Result<()> {
        let marker = (0..total).fold(0,|m,_| next_marker(m));
        if self.ports.len()!=ports || self.ports.values().any(|p|
            p.pulses!=u64::from(total) || p.marker!=marker || p.wqe!=total%DEFAULT_WQ_SIZE) {
            return Err("model session cursor mismatch".into());
        }
        Ok(())
    }

    // One ordinary TPC dispatch signals once from every rank. The host
    // verifies the exact count and clears after the completion group drains.
    pub(in crate::runtime::collective::prog_exchange) fn local(&mut self, cards: usize) -> Result<()> {
        for _ in 0..cards {
            let mut card = Card {sob:vec![0;2048],..Default::default()};
            for _ in 0..24 { card.write(513,SOB_ADD_ONE)?; }
            if card.sob[513]!=24 { return Err("local TPC count mismatch".into()); }
            self.drain(&mut card)?;
        }
        Ok(())
    }

    fn drain(&mut self, card: &mut Card) -> Result<()> {
        for (peak,observed) in self.peak.iter_mut().zip(card.peak) { *peak = (*peak).max(observed); }
        for id in (512..520).chain(768..801) {
            if card.sob[id]!=0 { card.write(id,sob_set(0).unwrap())?; }
        }
        if card.sob[512..520]!=[0;8] || card.sob[768..832]!=[0;64] {
            return Err("model residual counter after drain".into());
        }
        Ok(())
    }
}

struct Link {
    port: PlanPort,
    slots: VecDeque<Words>,
}

fn encode(plan: &ExchangePlan, memory: &[ExchangeMemory], port: PlanPort, cursor: Cursor) -> Result<Link> {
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
    let (table,crc) = plan.build_port_descs(port.src_card,port.dst_card,port.sub_nic)?;
    validate_desc_table(&owner,&lease,trig,&table).map_err(|e| format!("table: {e:?}"))?;
    // Validate the last directory slot, placing ports in the same order
    // as the live all-to-all registration. Slots 0..22 have lower addresses.
    let peer = port.dst_card - usize::from(port.dst_card > port.src_card);
    let slot = MAX_RESIDENT_PROGRAMS - 1;
    let off = table_offset(plan.card_count(),slot,3*peer + usize::from(port.sub_nic))?;
    let lo = PROG_HBM_SHARED_BASE.checked_add(u32::try_from(off)?).ok_or("model table overflow")?;
    let cmd = ProgCmd::register(1,slot as u32,lo,port.active_exchanges,crc,NET_MON_BASE+hw,
        trig,NIC_REGISTER_WAITER);
    cmd.validate(&owner,&lease,100,1).map_err(|e| format!("model REGISTER: {e:?}"))?;
    let mut slots = VecDeque::new();
    let mut token = cursor.marker;
    for (i, desc) in table.iter().enumerate() {
        token = next_marker(token);
        let slot = i as u32 % 8;
        let (w,len) = desc.slot_program(&owner,&lease,NET_MON_BASE+hw,trig,100,
            (cursor.wqe+i as u32) % DEFAULT_WQ_SIZE,slot,token).map_err(|e| format!("slot: {e:?}"))?;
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

    /// Replay a joined Compact program. Each synthetic application image
    /// holds the routes and matrix data as well as the wire buffers. Give
    /// each owner a disjoint table in the same 256 MiB window as its routes.
    /// Compact arithmetic models dense BF16 identity banks and null slots.
    pub fn replay_routed(graphs: &[Self], memory: &[ExchangeMemory], data: &mut [Vec<u8>],
        owners: &[CompactOwner], layout: ExchangeLayout) -> Result<Vec<usize>> {
        if owners.len()!=graphs.len() || memory.len()!=graphs.len() { return Err("missing Compact owner".into()); }
        let commands = commands(graphs.len())?;
        let dags = graphs.iter().enumerate().map(|(c,g)|
            g.compile_routed(c,memory[c],commands,owners[c],layout)
        ).collect::<Result<Vec<_>>>()?;
        Self::replay_bound(graphs,memory,data,&dags,&mut vec![vec![];graphs.len()])
    }

    fn replay_stock(graphs: &[Self], memory: &[ExchangeMemory], data: &mut [Vec<u8>], tiled: bool)
        -> Result<Vec<usize>> {
        let commands = commands(graphs.len())?;
        let dags = graphs.iter().enumerate().map(|(c,g)| {
            let m = *memory.get(c).ok_or("no card memory")?;
            g.compile_in(c,m,commands,m.hbm,m.hbm,tiled)
        }).collect::<Result<Vec<_>>>()?;
        Self::replay_bound(graphs, memory, data, &dags, &mut vec![vec![];graphs.len()])
    }

    pub(in crate::runtime) fn replay_bound(graphs: &[Self], memory: &[ExchangeMemory],
        data: &mut [Vec<u8>], dags: &[Dag], resident: &mut [Vec<(Span,Vec<u8>)>]) -> Result<Vec<usize>> {
        Self::replay_session(graphs,memory,data,dags,resident,&mut History::default())
    }

    pub(in crate::runtime::collective::prog_exchange) fn replay_session(graphs: &[Self],
        memory: &[ExchangeMemory], data: &mut [Vec<u8>], dags: &[Dag],
        resident: &mut [Vec<(Span,Vec<u8>)>], history: &mut History) -> Result<Vec<usize>> {
        let plan = graphs.first().ok_or("no cards")?.plan;
        if graphs.len() != dags.len() || graphs.len() != resident.len()
            || !(2..=HLS2_MODULES).contains(&graphs.len()) || graphs.len() != memory.len()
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
            expected.push(dag.exchange_counters());
            validate_cross_step_receive_reuse(&[ProgramBoundarySpans::from_dag_nodes(
                &graph.nodes, &graph.buffers, graph.plan.inter_step_barrier())?])?;
        }
        let mut links = plan.ports().iter().filter(|p| p.active_exchanges != 0)
            .map(|p| encode(plan,memory,*p,*history.ports.entry((p.src_card,p.link.local_port)).or_default())).collect::<Result<Vec<_>>>()?;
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
                    // CQ issue order is fixed even when the fabric delivers
                    // the second bank before the first.
                    let cursor = history.ports.get_mut(&(link.port.src_card,link.port.link.local_port)).unwrap();
                    cursor.marker = next_marker(cursor.marker);
                    if (w[8]>>8)&255 != cursor.wqe || (w[11]>>8)&255 != cursor.wqe || w[28]!=cursor.marker {
                        return Err("model ring cursor mismatch".into());
                    }
                    cursor.wqe = (cursor.wqe+1)%DEFAULT_WQ_SIZE;
                    cursor.pulses += 1;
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
                let reduction = (w[11] >> 16) & 0x7fff; // exclude ACKREQ
                if from == memory[src].dummy_tx.address() {
                    if reduction != 0 { return Err("reduction on dummy slot".into()); }
                    let _ = self::data(memory[dst].dummy_rx,to,len)?;
                } else {
                    let r = self::data(memory[src].hbm,from,len)?;
                    let out = self::data(memory[dst].hbm,to,len)?;
                    let payload = data[src][r].to_vec();
                    hw_reduce::deliver(reduction, &payload, &mut data[dst][out])?;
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
            if let Some(cursor) = &card.routing { cursor.finish()?; }
            if let Some(stream) = &card.stream { stream.finish()?; }
            if card.queues.iter().any(|q| !q.is_empty()) || card.fences != [0;26]
                || card.sob[792..801] != triggers || card.sob[801..803] != [0,0] || card.sob[512..516] != expected[c].map(|n| n as u16)
                || card.sob[516..520] != [0;4] {
                return Err(format!("card {c} stalled or residual counters").into());
            }
        }
        for card in &mut cards { history.drain(card)?; }
        Ok(cards.iter().map(|c| c.copies).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packets::dag::ExchangeStepSpec;

    #[test]
    fn replay_odd_even_sparse_and_paired() -> Result<()> {
        for (n,steps,paired) in [(2,1,false),(4,2,true),(3,17,false),(4,512,false),
            (5,2,false),(6,3,false),(7,2,false),(8,17,false),(8,2,true)] {
            let modules: Vec<_> = (0..n as u8).collect();
            let m = ExchangeMemory::offline_for_cards(
                Arena::hbm(0x1001_6000_ffe0_0000, 4 << 20)?.backing(),n)?;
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
    fn large_group_resident_tables_match_every_live_port_and_slot() -> Result<()> {
        for n in 2..=8 {
            let modules: Vec<u8> = (0..n as u8).rev().collect();
            let scale = if n>4 { ExchangeScale::QualifyFiveToEight } else { ExchangeScale::Standard };
            let plan = ExchangeSession::topology(&modules,30,scale)?;
            assert_eq!(ExchangeSession::topology(&modules,30,ExchangeScale::Standard).is_ok(),n<=4);
            for c in 0..n {
                let mut table_starts = BTreeSet::new();
                let active = plan.active_ports_from(c);
                assert_eq!(active.len(),3*(n-1));
                for p in active {
                    let peer = p.dst_card-usize::from(p.dst_card>p.src_card);
                    assert_eq!(p.src_table_slot,peer*3+usize::from(p.sub_nic));
                    for slot in 0..MAX_RESIDENT_PROGRAMS {
                        let off = table_offset(n,slot,p.src_table_slot)?;
                        assert!(table_starts.insert(off) && off.is_multiple_of(SHARED_TABLE_STRIDE));
                        assert!(off+SHARED_TABLE_STRIDE<=scale.table_bytes());
                        assert!(hbm_shared_ok(PROG_HBM_SHARED_BASE+off as u32,0,512));
                        if n<=4 { assert_eq!(off,(slot*9+p.src_table_slot) as u64*SHARED_TABLE_STRIDE); }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn eight_card_slots_sinks_and_thresholds() -> Result<()> {
        let allocation = Arena::hbm(0x1001_6000_8000_0000,2<<20)?.backing();
        let m = ExchangeMemory::offline_for_cards(allocation,8)?;
        let short = ExchangeMemory::offline(allocation)?;
        assert_eq!((m.dummy_rx.bytes(),short.dummy_rx.bytes()),(2688,1152));
        for n in [0,1,9] { assert!(ExchangeMemory::offline_for_cards(allocation,n).is_err()); }
        let mut ends = 0;
        for slot in 0..24 {
            for port in 0..21 {
                let off = table_offset(8,slot,port)?;
                assert_eq!(off,ends);
                assert!(hbm_shared_ok(PROG_HBM_SHARED_BASE+off as u32,0,512));
                ends += SHARED_TABLE_STRIDE;
            }
        }
        assert_eq!(ends,16_515_072);
        assert!(ends>COMMAND_BASE && ends<=TABLE_REGION);
        assert!(table_offset(8,24,0).is_err() && table_offset(8,0,21).is_err());
        assert_eq!(table_offset(2,23,2)?,(23*9+2)*SHARED_TABLE_STRIDE);

        let modules = [7,0,6,1,5,2,4,3];
        let empty = ExchangeStepSpec::all_gather_uneven(vec![None;8],vec![vec![None;8];8])
            .with_active_lanes(7);
        let specs = [empty.clone(),empty];
        let build = |rx| ExchangePlan::build(&modules,&specs,&[m.dummy_tx;8],&[rx;8],0);
        assert!(build(short.dummy_rx).is_err());
        let plan = build(m.dummy_rx)?.with_two_in_flight()?;
        let budget = plan.sob_budget(true);
        assert!(budget.is_valid());
        assert_eq!((budget.net_monitors_per_card,budget.max_arr_sob_value),(21,21));
        let mut bad = budget;
        bad.max_arr_sob_value = 22;
        assert!(!bad.is_valid());
        bad = budget;
        bad.max_trig_sob_value = 2;
        assert!(!bad.is_valid());
        bad = budget;
        bad.net_monitors_per_card = 22;
        assert!(!bad.is_valid());
        for c in 0..8 {
            let mut mask = 0;
            let mut sinks = BTreeSet::new();
            for p in plan.ports().iter().filter(|p| p.dst_card==c) {
                mask |= 1<<p.link.remote_port;
                let link = encode(&plan,&[m;8],*p,Cursor::default())?;
                for w in link.slots {
                    assert_eq!(w[20],64);
                    let dst = pair(&w[14..]);
                    assert!(sinks.insert(self::data(m.dummy_rx,dst,64)?.start));
                }
            }
            assert_eq!(mask,HLS2_INTERNAL_MASK);
            assert_eq!(sinks.into_iter().collect::<Vec<_>>(),(0..2688).step_by(64).collect::<Vec<_>>());
        }
        let mut nodes = vec![];
        for (k,sa,wa) in [(0,vec![],vec![2]),(1,vec![0],vec![1])] {
            nodes.push(Node {op:Operation::ExternalSignal(plan.signal_op(7,k)?),after:sa});
            nodes.push(Node {op:Operation::ExternalWait(plan.wait_op(7,k)?),after:wa});
        }
        plan.validate_dag(7,&nodes)?;
        let Operation::ExternalWait(wait) = &mut nodes[1].op else { unreachable!() };
        wait.expected_arrivals = 9;
        assert!(plan.validate_dag(7,&nodes).is_err());
        Ok(())
    }

    #[test]
    fn eight_card_maximum_shards_fit_sixty_steps_in_one_lease() -> Result<()> {
        // Inspect all encoded stripes without allocating a 30 GiB fabric.
        let size = 8u64<<20;
        let base = 0x1001_6000_ffc0_0000;
        let allocation = Arena::hbm(base,PREFIX + 60*8*size)?.backing();
        let m = ExchangeMemory::offline_for_cards(allocation,8)?;
        assert!(ExchangeMemory::offline_for_cards(Arena::hbm(base,PREFIX + 512*8*size)?.backing(),8).is_err());
        let mut specs = vec![];
        for k in 0..60 {
            let tx = m.hbm.subspan(k*8*size,size)?;
            let mut rx = vec![vec![None;8];8];
            for (dst,row) in rx.iter_mut().enumerate() {
                for (i,src) in (0..8).filter(|&src| src!=dst).enumerate() {
                    row[src] = Some(m.hbm.subspan((8*k+1+i as u64)*size,size)?);
                }
            }
            specs.push(ExchangeStepSpec::all_gather(vec![tx;8],rx));
        }
        let plan = ExchangePlan::build(&[0,1,2,3,4,5,6,7],&specs,&[m.dummy_tx;8],&[m.dummy_rx;8],0)?;
        assert_eq!(plan.ports().len(),168);
        for p in plan.ports() {
            let link = encode(&plan,&[m;8],*p,Cursor::default())?;
            assert_eq!((link.slots.len(),p.expected_local_acks),(60,4));
            let lane = usize::from(p.sub_nic);
            let off = [0,2_796_203,5_592_406][lane];
            for (step,w) in plan.steps().iter().zip(link.slots) {
                assert_eq!(w[20],[2_796_203,2_796_203,2_796_202][lane]);
                assert_eq!(pair(&w[12..]),step.send_spans[p.src_card].unwrap().address()+off);
                assert_eq!(pair(&w[14..]),step.recv_spans[p.dst_card][p.src_card].unwrap().address()+off);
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
            let link = encode(&plan,&[m;2],*p,Cursor::default())?;
            assert_eq!(link.slots.len(),60);
            assert_eq!(p.expected_local_acks,4);
            if p.sub_nic == 2 { assert_eq!(link.slots[0][13],0x1001_6001); }
        }
        let mut bad = steps[0].clone();
        bad.send_spans[0] = Some(m.hbm.subspan(0, u64::from(crate::packets::dag::MAX_EXCHANGE_BYTES) + 16)?);
        assert!(ExchangePlan::build(&[0,1],&[bad],&[m.dummy_tx;2],&[m.dummy_rx;2],0).is_err());
        Ok(())
    }

    #[test]
    fn exchange_span_exit_stamp_waits_for_stalled_final_tpc_reader() -> Result<()> {
        use crate::tpc::{Cache, IndexSpace, Tensor};
        let copy = Plan { kernel: Pointwise::Bf16Copy, unroll: 1 };
        let text = copy.emit()?;
        let kernel = copy.authenticate(Kernel::binary(&text)?)?;
        let digest = g2cf_proto::crypto::sha384(Kernel::binary(&text)?.text());
        let m = ExchangeMemory::offline(Arena::hbm(0x1001_6000_8000_0000, 4 << 20)?.backing())?;
        let code = m.hbm.subspan(0, crate::tpc::KERNEL_BYTES)?;
        let input = m.hbm.subspan(1 << 20, 256)?;
        let tx0 = m.hbm.subspan((1 << 20) + 4096, 256)?;
        let rx0 = m.hbm.subspan((1 << 20) + 8192, 256)?;
        let tx1 = m.hbm.subspan((1 << 20) + 12288, 256)?;
        let rx1 = m.hbm.subspan((1 << 20) + 16384, 256)?;
        let output = m.hbm.subspan((1 << 20) + 20480, 256)?;
        let ticks = m.hbm.subspan((1 << 20) + 24576, 512)?;
        let step0 = ExchangeStepSpec::all_gather(
            vec![tx0; 2],
            vec![vec![None, Some(rx0)], vec![Some(rx0), None]],
        );
        let step1 = ExchangeStepSpec::all_gather(
            vec![tx1; 2],
            vec![vec![None, Some(rx1)], vec![Some(rx1), None]],
        );
        let plan = ExchangePlan::build(&[0, 1], &[step0, step1], &[m.dummy_tx; 2], &[m.dummy_rx; 2], 0)?;
        let tile = |a: Span, b: Span| -> Result<Operation> {
            Ok(Operation::Tpc(kernel.launch(
                &[a, b, code],
                code,
                &[Tensor::dense(a, &[128, 1])?, Tensor::dense(b, &[128, 1])?],
                &[],
                IndexSpace { base: [0; 5], grid: [1; 5], box_size: [1; 5], first_tpc: 0 },
                Cache::Prefetch,
            )?))
        };
        // Producer -> sig0 -> wait0 -> sig1 -> wait1 -> final TPC reader (node 5).
        let sig0_addr = ticks.address();
        let wait0_addr = ticks.address() + 128;
        let nodes = vec![
            Node { op: tile(input, tx0)?, after: vec![] },
            Node { op: Operation::ExternalSignal(plan.signal_op(0, 0)?.with_timestamp(ticks.subspan(0, 128)?)), after: vec![0] },
            Node { op: Operation::ExternalWait(plan.wait_op(0, 0)?.with_timestamp(ticks.subspan(128, 128)?)), after: vec![1] },
            Node { op: Operation::ExternalSignal(plan.signal_op(0, 1)?), after: vec![2] },
            Node { op: Operation::ExternalWait(plan.wait_op(0, 1)?), after: vec![3] },
            Node { op: tile(rx1, output)?, after: vec![4] },
        ];
        let g = ExchangeGraph {
            plan: &plan,
            nodes,
            buffers: vec![input, tx0, rx0, tx1, rx1, output, ticks],
            reuse: vec![],
            kernels: vec![(code, &kernel)],
        };
        let cmd = Arena::hbm(0x1001_6000_5000_0000, COMMAND_STRIDE)?.backing();
        let dag = g.compile(0, m, cmd)?;
        let scratch = Arena::hbm(0x1001_6000_5300_0000, Dag::EXCHANGE_SPAN_PAGES as u64 * 4096)?.backing();
        let marked = dag.exchange_span_markers(scratch)?;
        let (entry_list, exit_list) = marked.exchange_span_boundary_lists()?;
        let entry_addr = scratch.address() + Dag::EXCHANGE_SPAN_ENTRY_OFFSET as u64;
        let exit_addr = scratch.address() + Dag::EXCHANGE_SPAN_EXIT_OFFSET as u64;

        // Decode entry + original DAG + exit onto one modeled Card so MME CP0
        // runs Entry -> DAG -> Exit in exact FIFO hardware order.
        let mut card = Card::decode(&dag, &g, digest)?;
        let mut entry_q = VecDeque::new();
        Card::control(&mut entry_q, 0, &entry_list.programs[0][0])?;
        while let Some(act) = entry_q.pop_back() {
            card.queues[0].push_front(act);
        }
        Card::control(&mut card.queues[0], 0, &exit_list.programs[0][0])?;

        // Stall the final TPC reader (node 5) after wait1!
        card.stalled = Some(5);
        let mut buf = vec![0u8; m.hbm.bytes() as usize];
        assert!(card.progress(&g, m, &mut buf, &mut [])?);
        // Entry and sig0 stamped; wait0 is blocked on arr0 (801).
        assert_eq!(card.stamps, [entry_addr, sig0_addr]);
        for _ in 0..3 {
            card.write(801, SOB_ADD_ONE)?;
        }
        assert!(card.progress(&g, m, &mut buf, &mut [])?);
        assert_eq!(card.stamps, [entry_addr, sig0_addr, wait0_addr]);
        // Deliver arr1 (802) so wait1 retires too — final TPC reader (node 5) is STILL stalled!
        for _ in 0..3 {
            card.write(802, SOB_ADD_ONE)?;
        }
        assert!(card.progress(&g, m, &mut buf, &mut [])?);
        // Exit stamp MUST NOT fire while final TPC reader (node 5) has not signaled SOB 513!
        assert_eq!(card.stamps, [entry_addr, sig0_addr, wait0_addr]);
        assert!(matches!(card.queues[0].front(), Some(Action::Wait(513, t)) if u32::from(*t) == dag.counters()[1]));

        // Unstall node 5 -> TPC reader retires, signals SOB 513, and MME CP0 emits exit_addr!
        card.stalled = None;
        assert!(card.progress(&g, m, &mut buf, &mut [])?);
        assert_eq!(card.stamps, [entry_addr, sig0_addr, wait0_addr, exit_addr]);
        assert!(card.queues.iter().all(VecDeque::is_empty));
        assert_eq!(card.sob[512], dag.counters()[0] as u16);
        assert_eq!(card.sob[513], dag.counters()[1] as u16);
        Ok(())
    }
}
