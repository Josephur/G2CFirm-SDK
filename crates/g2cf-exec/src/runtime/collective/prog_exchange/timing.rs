// SPDX-License-Identifier: MIT OR Apache-2.0
//! Optional controls for the standalone compute_eDMA test. The NIC image
//! has no clock instruction between its trigger fence and the WQE.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Path { Direct, Echo, Wire }

#[derive(Clone, Copy)]
pub(super) struct Trial {
    pub path: Path,
    pub bytes: u32,
    pub reverse: bool,
}

impl Trial {
    pub(super) fn wire(bytes: u32) -> Self { Self {path:Path::Wire,bytes,reverse:false} }

    pub(super) fn label(self) -> &'static str {
        match self.path {
            Path::Direct => "direct",
            Path::Echo => "echo",
            Path::Wire if self.reverse => "wire_reverse",
            Path::Wire => "wire",
        }
    }
}

pub(super) const SIZES: [u32;4] = [64,14336,57344,14336];

pub(super) fn trials() -> Vec<Trial> {
    let mut trials = vec![
        Trial {path:Path::Direct,..Trial::wire(14336)},
        Trial {path:Path::Echo,..Trial::wire(14336)},
    ];
    trials.extend(SIZES.map(Trial::wire));
    trials.last_mut().unwrap().reverse = true;
    trials
}

pub(super) fn echo(steps: u32) -> Vec<WtdDesc> {
    (0..steps).map(|k| WtdDesc::local_signal(k,
        if k%2==0 {PROG_ARR0_LBW} else {PROG_ARR1_LBW}, SOB_ADD_ONE,true,k%3,1)).collect()
}

// Bound each driver clock read with the same monotonic host clock on
// every card. A device tick lasts 20 ns. Select the narrowest interval
// without assuming a fixed offset or comparing raw PSOC words.
#[derive(Clone,Copy,Debug)]
pub(super) struct Anchor {
    pub tick: u64,
    pub lo: u64,
    pub hi: u64,
}

pub(super) type Sample<F> = fn(&F,usize,Instant) -> Result<Anchor>;

fn ns(origin: Instant) -> u64 { origin.elapsed().as_nanos() as u64 }

pub(super) fn sample(fab: &LiveProgExchangeFabric, c: usize, origin: Instant) -> Result<Anchor> {
    let mut best = None;
    for _ in 0..8 {
        let lo = ns(origin);
        let tick = fab.clock_tick(c)?;
        let hi = ns(origin);
        if best.is_none_or(|a:Anchor| hi-lo < a.hi-a.lo) {
            best = Some(Anchor {tick,lo,hi});
        }
    }
    best.ok_or_else(|| "missing PSOC clock".into())
}

#[derive(Clone,Copy)]
struct Scale {
    first: Anchor,
    last: Anchor,
    ticks: u32,
}

impl Scale {
    fn new(a: Anchor, b: Anchor) -> Result<Self> {
        let ticks = u32::try_from(b.tick.wrapping_sub(a.tick)).map_err(|_| "ambiguous PSOC epoch")?;
        if ticks==0 || a.hi<a.lo || b.hi<b.lo || b.lo<=a.hi {
            return Err("unordered calibration".into());
        }
        // As in runtime::clock, reject torn high/low samples. Fit the
        // observed rate, keeping both host brackets for the uncertainty.
        let wall = b.hi-a.lo;
        let nominal = u64::from(ticks)*20;
        if nominal.abs_diff(nominal.clamp(b.lo-a.hi,wall))>250_000+wall/100 {
            return Err("clock calibration disagrees with host interval".into());
        }
        Ok(Self {first:a,last:b,ticks})
    }

    // Midpoint and half-width in microseconds. Brackets account for clock
    // read latency and tick quantization under a linear clock-rate model.
    fn project(self, raw: u32) -> Result<(f64,f64)> {
        let dt = raw.wrapping_sub(self.first.tick as u32);
        if dt==0 || dt>=self.ticks { return Err("timestamp outside calibration".into()); }
        let f = f64::from(dt)/f64::from(self.ticks);
        let lerp = |x:u64,y:u64| (x as f64+f*(y-x) as f64)/1000.;
        let lo = lerp(self.first.lo,self.last.lo);
        let hi = lerp(self.first.hi,self.last.hi);
        Ok(((lo+hi)*0.5,(hi-lo)*0.5+0.040))
    }
}

pub(super) struct Capture {
    origin: Instant,
    trial: Trial,
    before: Vec<Anchor>,
    after: Vec<Anchor>,
    submit: Vec<(u64,u64)>,
    times: Vec<Vec<(f64,f64)>>,
    error: f64,
}

impl Capture {
    pub(super) fn start<F>(fab: &F, n: usize, read: Sample<F>, trial: Trial) -> Result<Self> {
        let origin = Instant::now();
        let before = (0..n).map(|c| read(fab,c,origin)).collect::<Result<_>>()?;
        Ok(Self {origin,trial,before,after:vec![],submit:vec![(0,0);n],times:vec![],error:0.})
    }

    pub(super) fn submitting(&mut self, c: usize) { self.submit[c].0 = ns(self.origin); }
    pub(super) fn submitted(&mut self, c: usize) { self.submit[c].1 = ns(self.origin); }

    pub(super) fn finish<F>(&mut self, fab: &F, read: Sample<F>) -> Result<()> {
        self.after = (0..self.before.len()).map(|c| read(fab,c,self.origin)).collect::<Result<_>>()?;
        Ok(())
    }

    pub(super) fn record(&mut self, c:usize, module:u8, raw:&[u8], stats:&CardClockStats) -> Result<()> {
        let scale = Scale::new(self.before[c],self.after[c])?;
        let mut times = vec![];
        let mut error = 0f64;
        for pair in raw.chunks_exact(TS_PAIR_STRIDE) {
            let at = |i| scale.project(u32::from_le_bytes(pair[i..i+4].try_into().unwrap()));
            let (start,es) = at(0)?;
            let (end,ee) = at(128)?;
            error = error.max(es).max(ee);
            if start>=end { return Err("unordered exchange timestamps".into()); }
            times.push((start,end));
        }
        let (begin,end) = self.submit[c];
        let (first,release) = times[0];
        let rest = stats.rest.ok_or("timing needs at least two steps")?;
        println!("CLOCK path={} bytes={} mod={module} submit_us={:.3}..{:.3} first_trigger_us={first:.3} first_release_us={release:.3} calibrated_half_width_us={error:.3} first_elapsed_us={:.2} rest_p50_p99_max_us={:.2}/{:.2}/{:.2}",
            self.trial.label(),self.trial.bytes,begin as f64/1000.,end as f64/1000.,
            stats.first_us(),rest.p50_us(),rest.p99_us(),rest.max_us());
        self.times.push(times);
        self.error = self.error.max(error);
        Ok(())
    }

    pub(super) fn summarize(self) -> (f64,f64) {
        let mut trigger_spread = vec![];
        let mut release_spread = vec![];
        let mut tail = vec![];
        for k in 0..self.times[0].len() {
            let mut start = (f64::INFINITY, f64::NEG_INFINITY);
            let mut end = start;
            for times in &self.times {
                let (t,r) = times[k];
                start = (start.0.min(t),start.1.max(t));
                end = (end.0.min(r),end.1.max(r));
            }
            trigger_spread.push(start.1-start.0);
            release_spread.push(end.1-end.0);
            tail.push(end.1-start.1);
        }
        let describe = |name:&str, a:&mut [f64]| {
            let (first,rest) = a.split_first_mut().unwrap();
            rest.sort_by(f64::total_cmp);
            let percentile = |p:usize| rest[(p*rest.len()).div_ceil(100)-1];
            println!("ALIGN path={} bytes={} metric={name} first_us={first:.3} rest_p50_p99_max_us={:.3}/{:.3}/{:.3} diff_half_width_us={:.3}",
                self.trial.label(),self.trial.bytes,percentile(50),percentile(99),percentile(100),2.*self.error);
            percentile(50)
        };
        describe("trigger_spread",&mut trigger_spread);
        describe("release_spread",&mut release_spread);
        (tail[0],describe("last_trigger_to_last_release",&mut tail))
    }
}

#[derive(Default)]
pub(super) struct Split {
    local: Vec<Vec<f64>>,
    wire: Vec<(f64,f64)>,
}

impl Split {
    pub(super) fn add(&mut self, trial: Trial, cap: Capture, cards: &[(u8,String,CardClockStats)]) {
        let width = 2.*cap.error;
        let (_,tail) = cap.summarize();
        if trial.path==Path::Wire {
            self.wire.push((tail,width));
        } else {
            self.local.push(cards.iter().map(|(_,_,stats)| stats.rest.unwrap().p50_us()).collect());
        }
    }

    pub(super) fn report(&self, modules:&[u8]) -> Result<()> {
        let [direct,echo] = &self.local[..] else {return Err("missing controls".into())};
        let &[(small,e0),(middle,e1),(large,e2),(reversed,e3)] = &self.wire[..] else {
            return Err("missing wire sweeps".into());
        };
        for (i,&module) in modules.iter().enumerate() {
            println!("CONTROL mod={module} direct_us={:.3} echo_us={:.3} echo_minus_direct_us={:.3}",
                direct[i],echo[i],echo[i]-direct[i]);
        }
        let median = |values:&[f64]| {
            let mut sorted = values.to_vec();
            sorted.sort_by(f64::total_cmp);
            (sorted[(sorted.len()-1)/2]+sorted[sorted.len()/2])/2.
        };
        let d = median(direct);
        let e = median(echo);
        println!("ESTIMATE release_proxy_us={d:.3} trigger_and_local_nic_proxy_us={:.3} fixed_wire_residual_us={:.3} size_delta_14KiB_us={:.3} aligned_14KiB_us={middle:.3}",
            e-d,small-e,middle-small);
        // Signed contrasts, never clamp a negative estimate or imply that
        // controls on different critical paths are individual NIC timestamps.
        println!("CONTRAST last_trigger_to_last_release_p50_us 14KiB_minus_64B={:.3} 56KiB_minus_14KiB={:.3} reverse_minus_forward_14KiB={:.3} calibration_half_widths_us={:.3}/{:.3}/{:.3}",
            middle-small,large-middle,reversed-middle,e1+e0,e2+e1,e3+e1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_skew_is_separate_from_the_last_trigger_interval() {
        // The early card waits 17 us. Both release 6 us after the
        // last trigger, including when the submission order flips.
        let capture = |reverse| {
            let mut times = vec![vec![(0.,17.),(25.,31.),(45.,51.)],
                vec![(11.,17.),(25.,31.),(45.,51.)]];
            if reverse { times.reverse(); }
            Capture {origin:Instant::now(), trial:Trial {reverse,..Trial::wire(14336)},
                before:vec![],after:vec![],submit:vec![],times,error:0.2}
        };
        assert_eq!(capture(false).summarize(),(6.,6.));
        assert_eq!(capture(true).summarize(),(6.,6.));
    }

    #[test]
    fn independent_epochs_interpolate_through_low_word_wrap() -> Result<()> {
        let before = Anchor {tick:(4<<32)-50,lo:1000,hi:1200};
        let after = Anchor {tick:(4<<32)+50,lo:3000,hi:3200};
        let scale = Scale::new(before,after)?;
        let (t,e) = scale.project(0)?;
        assert!((t-2.1).abs()<1e-9 && (e-0.14).abs()<1e-9);
        assert!(scale.project(50).is_err());
        assert!(scale.project(before.tick as u32).is_err());
        assert!(Scale::new(before,Anchor {tick:after.tick+(1<<32),..after}).is_err());
        assert!(Scale::new(before,Anchor {tick:after.tick+1_000_000,..after}).is_err());
        assert!(Scale::new(before,Anchor {lo:1100,..after}).is_err());
        Ok(())
    }
}
