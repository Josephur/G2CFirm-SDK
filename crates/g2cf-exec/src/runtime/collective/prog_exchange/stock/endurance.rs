// SPDX-License-Identifier: MIT OR Apache-2.0
//! Successful all-to-all traffic in one joined session.
use super::*;
use crate::packets::dag::{Dag, MAX_RESIDENT_PROGRAMS};
use g2cf_proto::network::prog::next_marker;
use session::model::History;

const SLOTS: usize = MAX_RESIDENT_PROGRAMS;
const ROUNDS: usize = 17;
const REPLACE: usize = 8;
const STEPS: [u32;2] = [258,254];
const RUNS: u32 = (SLOTS*ROUNDS) as u32;
const TOTAL: u32 = SLOTS as u32*(STEPS[0]*REPLACE as u32 + STEPS[1]*(ROUNDS-REPLACE) as u32);
const BYTES: usize = 256;
const STRIDE: u64 = 384 << 10;
const BANK: u64 = STRIDE*2*SLOTS as u64;
const CONFIG: DagConfig = DagConfig {hbm_bytes:BANK+(1<<20),shared_bytes:88<<20};
const _: () = assert!(RUNS==408 && TOTAL==104400);

fn order(round: usize) -> impl Iterator<Item=usize> {
    (0..SLOTS).map(move |i| (round+5*i)%SLOTS)
}

struct Slot {
    plan: ExchangePlan,
    layouts: Vec<Layout>,
    dags: Vec<Dag>,
}

impl Slot {
    fn new(modules: &[u8], placement: &[Placement], generation: usize, slot: usize) -> Result<Self> {
        let ix = generation*SLOTS+slot;
        let trial = Trial {reader:Reader::Edma,paired:false,load:false,trace:CopyTrace::Off,report:JoinedReportOptions::default()};
        let mut layouts = vec![];
        let mut memory = vec![];
        for mut p in placement.iter().copied() {
            memory.push(p.wire);
            p.wire.hbm = at(p.wire.hbm,ix,STRIDE)?;
            p.data = at(p.data,ix,STRIDE)?;
            layouts.push(Layout::new(p,BYTES as u32,STEPS[generation],modules.len()-1,trial)?);
        }
        let plan = schedule(modules,&memory,&layouts,BYTES as u32,STEPS[generation],false)?;
        Ok(Self {plan,layouts,dags:vec![]})
    }

    fn graphs<'a>(&'a self, kernel: &'a Authenticated<'a>) -> Result<Vec<ExchangeGraph<'a>>> {
        self.layouts.iter().enumerate().map(|(c,l)| Ok(graph(&self.plan,c,l,kernel,false)?.0)).collect()
    }

    fn compile(&mut self, placement: &[Placement], kernel: &Authenticated<'_>, slot: usize) -> Result<()> {
        // Reserve room for all 24 command images, one incoming replacement
        // before release, local program and code. Count actual command pages.
        let commands = Arena::hbm(0x1001_6000_5000_0000 + (slot as u64)*(4<<20),4<<20)?.backing();
        let graphs = self.graphs(kernel)?;
        self.dags = graphs.iter().zip(placement).enumerate().map(|(c,(g,p))|
            g.compile_in(c,p.wire,commands,p.data,p.code,false)).collect::<Result<_>>()?;
        Ok(())
    }

    fn inputs(&self, run: u32) -> Vec<Vec<u8>> {
        (0..self.layouts.len()).map(|c| {
            let mut input = Vec::new();
            for k in 0..self.plan.user_exchange_count() as u32 {
                for word in 0..BYTES as u32/4 {
                    let tag = (run<<20) | (k<<10) | ((c as u32)<<6) | word;
                    input.extend_from_slice(&tag.to_le_bytes());
                }
            }
            input
        }).collect()
    }

    fn verify(&self, c: usize, run: u32, inputs: &[Vec<u8>], output: &[u8]) -> Result<()> {
        if output.len() as u64 != self.layouts[c].output.bytes() { return Err("short output".into()); }
        let mut parts = output.chunks_exact(BYTES);
        for k in 0..self.plan.user_exchange_count() {
            for (src,input) in inputs.iter().enumerate().filter(|(src,_)| *src!=c) {
                if parts.next()!=Some(&input[k*BYTES..][..BYTES]) {
                    return Err(format!("endurance mismatch program {run} step {k} card {c} sender {src}").into());
                }
            }
        }
        Ok(())
    }

    fn launch(&self, s: &mut ExchangeSession, slot: usize, run: u32) -> Result<()> {
        let inputs = self.inputs(run);
        for (c,l) in self.layouts.iter().enumerate() {
            s.upload(c,l.input,&inputs[c])?;
            for b in [l.tx,l.rx,l.output] { s.upload(c,b,&vec![0xa5;b.bytes() as usize])?; }
        }
        s.run(slot as u8)?;
        for (c,l) in self.layouts.iter().enumerate() {
            self.verify(c,run,&inputs,&s.download(c,l.output)?)?;
        }
        Ok(())
    }
}

pub(super) fn audit(before: &[ProgCtrl], after: &[ProgCtrl], ports: usize, runs: u32, total: u32) -> Result<()> {
    if before.len()!=ports || after.len()!=ports { return Err("missing endurance port".into()); }
    for (i,(a,b)) in before.iter().zip(after).enumerate() {
        if b.prog_runs.wrapping_sub(a.prog_runs)!=runs || b.pulses().wrapping_sub(a.pulses())!=u64::from(total)
            || b.last_marker!=(0..total).fold(a.last_marker,|m,_| next_marker(m))
            || b.wqe_index!=(a.wqe_index+total%DEFAULT_WQ_SIZE)%DEFAULT_WQ_SIZE {
            return Err(format!("resident port {i} run, pulse, marker or WQE mismatch").into());
        }
    }
    Ok(())
}

fn live(s: &mut ExchangeSession, locals: &mut [Local], modules: &[u8], deadline: Instant) -> Result<()> {
    let mut placement = vec![];
    for (c,work) in locals.iter().enumerate() {
        placement.push(Placement {wire:s.memory()[c],data:s.alloc_hbm(c,BANK)?.span(),code:work.code.span()});
    }
    let text = COPY.emit()?;
    let kernel = COPY.authenticate(Kernel::binary(&text)?)?;
    let mut slots = vec![];
    let mut before = vec![];
    let mut runs = 0;
    for round in 0..ROUNDS {
        if round==0 || round==REPLACE {
            let generation = usize::from(round!=0);
            slots.clear();
            for id in 0..SLOTS {
                check_time(deadline)?;
                let slot = Slot::new(modules,&placement,generation,id)?;
                s.register(id as u8,&slot.graphs(&kernel)?)?;
                slots.push(slot);
            }
            let snapshot = s.port_snapshot(SLOTS,generation as u32+1)?;
            if round==0 { before = snapshot; }
        }
        for id in order(round) {
            check_time(deadline)?;
            slots[id].launch(s,id,runs)?;
            for (c,work) in locals.iter_mut().enumerate() { work.run_joined(s,c)?; }
            runs += 1;
        }
        println!("ENDURANCE round={} programs={runs} last_steps={} mismatches=0",round+1,STEPS[usize::from(round>=REPLACE)]);
    }
    let ports = 3*modules.len()*(modules.len()-1);
    audit(&before,&s.port_snapshot(SLOTS,2)?,ports,RUNS,TOTAL)?;
    check_time(deadline)?;
    println!("AUDIT ports={ports} slots={SLOTS} generations=2 programs={RUNS} exchanges_per_port={TOTAL} local_per_card={} counters=zero markers=zero mismatches=0",locals[0].runs);
    Ok(())
}

fn slice(buf: &mut [u8], arena: Span, b: Span) -> Result<&mut [u8]> {
    if !arena.contains(b) { return Err("endurance span outside arena".into()); }
    let start = usize::try_from(b.address()-arena.address())?;
    Ok(&mut buf[start..start+b.bytes() as usize])
}

fn offline(modules: &[u8], full: bool, deadline: Instant) -> Result<()> {
    let n = modules.len();
    let p = Placement {
        wire: ExchangeMemory::offline(Arena::hbm(0x1001_6001_8000_0000,BANK+session::PREFIX)?.backing())?,
        data: Arena::hbm(0x1001_6004_8000_0000,BANK)?.backing(),
        code: Arena::hbm(0x1001_6000_5900_0000,KERNEL_BYTES)?.backing(),
    };
    let placement = vec![p;n];
    let text = COPY.emit()?;
    let kernel = COPY.authenticate(Kernel::binary(&text)?)?;
    if !full {
        for generation in 0..2 {
            Slot::new(modules,&placement,generation,SLOTS-1)?.compile(&placement,&kernel,SLOTS-1)?;
        }
        return Ok(());
    }
    let memory = vec![p.wire;n];
    let mut wire = vec![vec![0;BANK as usize];n];
    let mut resident = vec![vec![(p.data,vec![0;BANK as usize])];n];
    let mut history = History::default();
    history.local(n)?;
    let mut slots = vec![];
    let mut runs = 0;
    for round in 0..ROUNDS {
        if round==0 || round==REPLACE {
            let generation = usize::from(round!=0);
            for id in 0..SLOTS {
                check_time(deadline)?;
                let mut slot = Slot::new(modules,&placement,generation,id)?;
                slot.compile(&placement,&kernel,id)?;
                if generation==0 { slots.push(slot); } else { slots[id]=slot; }
            }
        }
        for id in order(round) {
            check_time(deadline)?;
            let slot = &slots[id];
            let inputs = slot.inputs(runs);
            for (c,l) in slot.layouts.iter().enumerate() {
                let data = &mut resident[c][0].1;
                slice(data,p.data,l.input)?.copy_from_slice(&inputs[c]);
                slice(data,p.data,l.output)?.fill(0xa5);
                for b in [l.tx,l.rx] { slice(&mut wire[c],p.wire.hbm,b)?.fill(0xa5); }
            }
            ExchangeGraph::replay_session(&slot.graphs(&kernel)?,&memory,&mut wire,&slot.dags,&mut resident,&mut history)?;
            for (c,l) in slot.layouts.iter().enumerate() {
                slot.verify(c,runs,&inputs,slice(&mut resident[c][0].1,p.data,l.output)?)?;
            }
            history.local(n)?;
            runs += 1;
        }
        println!("DRY_RUN endurance round={} programs={runs} pages={}",round+1,slots[0].dags[0].command_pages());
    }
    history.audit(3*n*(n-1),TOTAL)?;
    if history.peak != [24,2580,17,1,3*(n-1) as u16] { return Err(format!("unexpected SOB peaks {:?}",history.peak).into()); }
    check_time(deadline)?;
    println!("DRY_RUN status=PASS programs={runs} exchanges_per_port={TOTAL} peak_tpc_edma_ack_trigger_arrival={:?} residual=0",history.peak);
    Ok(())
}

/// Cycle and replace all 24 slots on one connection. With `dry_run`,
/// execute the entire encoded all-to-all schedule without opening a card.
/// The traffic shape, program lengths and launch order are fixed.
pub fn run_endurance(cfg: ProgExchangeConfig) -> Result<u8> {
    if cfg.mode!=ExchangeMode::AllToAll || !cfg.wait_armed || cfg.pace_us!=0 || cfg.prog_sha.is_some() {
        return Err("endurance requires all-to-all, pre-arm, pinned images and zero pacing".into());
    }
    ProgExchangePlan::build(&ProgExchangeConfig {sizes:vec![4096],steps:STEPS[0],..cfg.clone()})?;
    let deadline = Instant::now()+Duration::from_secs(cfg.timeout_secs);
    offline(&cfg.modules,cfg.dry_run,deadline)?;
    if cfg.dry_run { return Ok(EXIT_PASS); }
    joined(&cfg,"endurance",BANK as u32,(CONFIG,ExchangeScale::Standard),deadline,false,|s,local| live(s,local,&cfg.modules,deadline))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_round_visits_every_slot_and_replaces_the_full_directory() {
        let mut previous = None;
        let mut steps = 0;
        for round in 0..ROUNDS {
            let mut seen = [false;SLOTS];
            for id in order(round) {
                assert_ne!(previous,Some(id));
                assert!(!seen[id]);
                seen[id] = true;
                previous = Some(id);
                steps += STEPS[usize::from(round>=REPLACE)];
            }
            assert!(seen.iter().all(|v| *v));
        }
        assert_eq!(steps,TOTAL);
    }

    #[test]
    fn audit_detects_a_lost_launch_pulse_marker_or_wqe_across_wrap() {
        let a = ProgCtrl {prog_runs:u32::MAX,pulses_lo:u32::MAX,last_marker:0x7fff_ffff,wqe_index:63,..Default::default()};
        let b = ProgCtrl {prog_runs:RUNS-1,pulses_lo:TOTAL-1,pulses_hi:1,
            last_marker:TOTAL,wqe_index:(63+TOTAL)%64,..Default::default()};
        audit(&[a],&[b],1,RUNS,TOTAL).unwrap();
        assert!(audit(&[a],&[b],2,RUNS,TOTAL).is_err());
        for bad in [ProgCtrl {prog_runs:b.prog_runs-1,..b},ProgCtrl {pulses_hi:0,..b},
            ProgCtrl {last_marker:0,..b},ProgCtrl {wqe_index:0,..b}] {
            assert!(audit(&[a],&[bad],1,RUNS,TOTAL).is_err());
        }
    }

    #[test]
    fn stale_payload_and_previous_generation_cannot_pass() -> Result<()> {
        let p = Placement {
            wire: ExchangeMemory::offline(Arena::hbm(0x1001_6001_8000_0000,BANK+session::PREFIX)?.backing())?,
            data: Arena::hbm(0x1001_6004_8000_0000,BANK)?.backing(),
            code: Arena::hbm(0x1001_6000_5900_0000,KERNEL_BYTES)?.backing(),
        };
        let a = Slot::new(&[0,1],&[p;2],0,SLOTS-1)?;
        let b = Slot::new(&[0,1],&[p;2],1,SLOTS-1)?;
        assert_ne!(a.plan.schedule_digest(),b.plan.schedule_digest());
        assert!(!a.layouts[1].rx.overlaps(b.layouts[1].rx));
        let inputs = b.inputs(RUNS-1);
        b.verify(1,RUNS-1,&inputs,&inputs[0])?;
        assert!(b.verify(1,RUNS-1,&inputs,&b.inputs(RUNS-2)[0]).is_err());
        let mut bad = inputs[0].clone();
        *bad.last_mut().unwrap() ^= 1;
        assert!(b.verify(1,RUNS-1,&inputs,&bad).is_err());
        Ok(())
    }
}
