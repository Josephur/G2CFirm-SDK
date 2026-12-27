// SPDX-License-Identifier: MIT OR Apache-2.0
//! Optional TPC-only load diagnostic. Borrow free command pages for this
//! one submission. No rank marker, allocation or extra CCB in normal runs.
use super::*;
use crate::{packets::{Group, dag::WorkerSlot}, runtime::clock::Bracket};

pub(super) struct Capture {
    pub(super) image: ExchangeImage,
    slots: Vec<(usize,WorkerSlot)>,
    copies: Vec<usize>,
}

impl Capture {
    fn build(dag: &Dag, scratch: Span, steps: usize, arrivals: bool) -> Result<Self> {
        let mut copies = vec![];
        for d in 0..dag.increments() as usize {
            let lists = dag.exchange_lists(d)?;
            if lists.len()==2 && lists[0].group==Group::Tpc && lists[0].contexts.len()==1
                && lists[1].group==Group::Mme && lists[1].contexts.is_empty() {
                copies.push(d);
            }
        }
        if steps==0 || copies.len()!=steps || dag.uses_compact_mme() {
            return Err("trace needs one TPC copy dispatched with each wait".into());
        }
        let (marked,slots) = if arrivals { dag.arrival_markers(scratch,&copies)? }
            else { dag.worker_markers(scratch)? };
        let workers = 24*(2*steps+1);
        let extra = if arrivals {2*steps} else {0};
        if marked.increments()!=dag.increments() || marked.counters()!=dag.counters()
            || slots.len()!=workers+extra || slots[..workers].iter().any(|s| s.group!=Group::Tpc)
            || slots[workers..].iter().any(|s| s.group!=Group::Mme)
            || copies.iter().any(|&d| slots[..workers].iter().filter(|s| s.dispatch==d).count()!=24) {
            return Err("unexpected TPC rank coverage".into());
        }
        Ok(Self {image:ExchangeImage::Fixed(Box::new(marked)),
            slots:slots.into_iter().map(|s|(0,s)).collect(),copies})
    }
}

pub(in crate::runtime::collective::prog_exchange) fn preflight(dag: &Dag, steps: usize, arrivals: bool) -> Result<()> {
    let pages = dag.worker_pages()+if arrivals {2*steps} else {0};
    let scratch = Arena::hbm(0x1001_6000_5300_0000,pages as u64*4096)?.backing();
    let capture = Capture::build(dag,scratch,steps,arrivals)?;
    capture.image.graph().enqueue(Ccb::new(0,256,64)?,1,crate::packets::Completion {
        index:1,tdr:true,force_order_inc:1
    },[4,24],128)?.finish()?;
    Ok(())
}

impl ExchangeSession {
    pub(in crate::runtime::collective::prog_exchange) fn run_copy_trace(&mut self,
        slot: u8, ticks: &[Span], arrivals: bool) -> Result<()> {
        self.idle()?;
        let ix = usize::from(slot);
        let program = self.core.slots.get(ix).and_then(Option::as_ref).ok_or("missing trace slot")?;
        if program.cards.len()!=ticks.len() { return Err("missing trace timestamps".into()); }
        let mut captures = vec![];
        for (c,card) in program.cards.iter().enumerate() {
            let dag = card.image.graph();
            let steps = (ticks[c].bytes()/256) as usize;
            let pages = dag.worker_pages()+if arrivals {2*steps} else {0};
            let storage = self.card(c)?.exchange_trace_scratch(pages)?;
            captures.push(Capture::build(dag,storage,steps,arrivals)?);
        }
        for (c,capture) in captures.iter().enumerate() {
            let (span,image) = capture.image.graph().image();
            self.local(c,|card| {
                card.exchange_upload(span,image)?;
                if card.exchange_download(span)?!=image { return Err("trace staging mismatch".into()); }
                Ok(())
            })?;
        }
        let before = (0..captures.len()).map(|c| self.card(c)?.exchange_clock()).collect::<Result<Vec<_>>>()?;
        let images: Vec<&ExchangeImage> = captures.iter().map(|c| &c.image).collect();
        self.core.arm_checked(slot, ix, Some(&images)).map_err(|e| self.stop_on_error(e))?;
        self.submit()?;
        for (c,capture) in captures.iter().enumerate() {
            let clock = Bracket::new(&before[c],&self.card(c)?.exchange_clock()?)?;
            let ranks = self.local(c,|card| card.exchange_workers(capture.image.graph(),&capture.slots,clock))?;
            let raw = self.download(c,ticks[c])?;
            for (k,&d) in capture.copies.iter().enumerate() {
                let at = |i| clock.lift(u32::from_le_bytes(raw[i..i+4].try_into().unwrap()));
                let trigger = at(k*256)?;
                let arrival = at(k*256+128)?;
                let relative = |v:u64| v.wrapping_sub(trigger) as i64;
                let (workers,control) = ranks.split_at(24*(2*capture.copies.len()+1));
                let copy = workers.iter().filter(|r| r.dispatch==d);
                let first = copy.clone().map(|r| relative(r.interval.start)).min().ok_or("no start")?;
                let last = copy.map(|r| relative(r.interval.end)).max().ok_or("no end")?;
                let release = relative(arrival);
                if release<=0 || last<=first { return Err("non-monotone copy trace".into()); }
                if arrivals {
                    let relay = control[2*k].interval;
                    let gate = control[2*k+1].interval;
                    let times = [relay.start,relay.end,gate.start,gate.end,arrival].map(relative);
                    if times[0]<0 || times.windows(2).any(|p| p[0]>p[1]) {
                        return Err("unordered relay or arrival timestamps".into());
                    }
                    let [a,b,c0,arm,done] = times.map(|t| t as f64/50.);
                    println!("GATE mod={} step={k} relay_start_us={a:.2} relay_end_us={b:.2} list_start_us={c0:.2} before_arm_us={arm:.2} release_us={done:.2} ready_gate_us={:.2} arrival_gate_us={:.2} excess_us={:.2}",
                        self.core.topology.modules[c],arm-c0,done-arm,(done-arm)-(arm-c0));
                }
                println!("COPY mod={} step={k} entry_us={:.2} end_us={:.2} arrival_us={:.2} ranks=24",
                    self.core.topology.modules[c],first as f64/50.0,last as f64/50.0,release as f64/50.0);
            }
        }
        Ok(())
    }
}
