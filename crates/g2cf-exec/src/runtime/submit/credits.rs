// SPDX-License-Identifier: MIT OR Apache-2.0
//! Ordered compute CG credits and conservative host ring reclamation.
//! A partial CG observation releases slots immediately. Ring bytes stay
//! reserved until the final barrier in the corresponding doorbell retires.

use super::*;
use std::collections::VecDeque;

const AVAILABLE: usize = CCB as usize - 256;

/// Host observations from one credit-paced run. Counts describe publication
/// and blocking decisions, never physical engine activity.
#[derive(Clone, Copy, Debug, Default)]
pub struct StreamStats {
    pub submissions: u32,
    pub credit_waits: u32,
    pub credit_wait: Duration,
    pub peak_credits: u32,
    pub peak_ring_bytes: usize,
    /// Waits that needed the latest published target to free enough space.
    pub full_drains: u32,
}

pub(in crate::runtime) struct Credits {
    initial: CompletionGroupInfoV3,
    observed: u64,
    published: u64,
    reserved: usize,
    ring: VecDeque<(u64, usize)>,
    stats: StreamStats,
}

impl Credits {
    pub(in crate::runtime) fn new(state: CompletionGroupInfoV3) -> Result<Self> {
        if state.force_order != 1
            || state.force_order_inc_value != 1
            || state.sos_num < 2
            || state.is_direct_mode != 0
            || state.num_slave_schedulers != 0
        {
            return Err("streaming requires a force-ordered compute CG".into());
        }
        Ok(Self {
            initial: state,
            observed: state.current_value,
            published: state.current_value,
            reserved: 0,
            ring: VecDeque::new(),
            stats: StreamStats::default(),
        })
    }

    pub(in crate::runtime) fn published(&self) -> u64 {
        self.published
    }

    pub(in crate::runtime) fn observed(&self) -> u64 {
        self.observed
    }

    /// Note finished work without waiting for more.
    pub(in crate::runtime) fn poll(&mut self, port: &mut Port, dev: &Device) -> Result<()> {
        let mut now = CompletionGroupInfoV3::default();
        // SAFETY: the CG is live and the output is full sized.
        let status = unsafe { (dev.api.scal_completion_group_get_infoV3)(port.cg, &mut now) };
        check("completion info", status)?;
        if !same_binding(&now, &self.initial) {
            return Err("completion group changed while polling".into());
        }
        // Take a new value only through the checks of a normal wait. One
        // beyond the published target fails there.
        self.wait(port, dev, now.current_value.min(self.published))?;
        Ok(())
    }

    // Earliest safe observation. Leave one slot and a full fetch free.
    fn required(&self, bytes: usize, increments: u32) -> Result<(u64, u64)> {
        if !(1..=AVAILABLE).contains(&bytes)
            || increments == 0
            || increments >= self.initial.sos_num
        {
            return Err("batch exceeds ring or CG capacity".into());
        }
        let next = self
            .published
            .checked_add(increments.into())
            .ok_or("CG wrap")?;
        let mut need = self
            .observed
            .max(next.saturating_sub(u64::from(self.initial.sos_num - 1)));
        let mut room = AVAILABLE - self.reserved;
        for &(target, n) in &self.ring {
            if room >= bytes {
                break;
            }
            room += n;
            need = need.max(target);
        }
        if need > self.published || room < bytes {
            return Err("inconsistent compute credits".into());
        }
        Ok((need, next))
    }

    fn record(&mut self, target: u64, bytes: usize) {
        self.published = target;
        self.reserved += bytes;
        self.ring.push_back((target, bytes));
        self.stats.submissions += 1;
        self.stats.peak_credits = self.stats.peak_credits.max((target - self.observed) as u32);
        self.stats.peak_ring_bytes = self.stats.peak_ring_bytes.max(self.reserved);
    }

    fn observe(&mut self, state: CompletionGroupInfoV3, target: u64) -> Result<()> {
        if !(self.observed..=self.published).contains(&state.current_value)
            || state.current_value < target
            || !same_binding(&state, &self.initial)
        {
            return Err("unexpected CG progress or configuration during streaming".into());
        }
        self.observed = state.current_value;
        while self
            .ring
            .front()
            .is_some_and(|&(end, _)| end <= self.observed)
        {
            self.reserved -= self.ring.pop_front().unwrap().1;
        }
        Ok(())
    }

    pub(in crate::runtime) fn wait(
        &mut self,
        port: &mut Port,
        dev: &Device,
        target: u64,
    ) -> Result<Instant> {
        if target > self.published {
            return Err("unknown compute target".into());
        }
        if target <= self.observed {
            return Ok(Instant::now());
        }
        let completed = port.wait_through(dev, target, self.published)?;
        self.observe(port.state, target)?;
        Ok(completed)
    }

    // A caller that sees an error must retire every earlier publication
    // before restoring modes, freeing storage, or releasing the card.
    // Everything has retired when this returns, also with an error. The error
    // says that the last completion was late or unexpected.
    pub(in crate::runtime) fn settle(&mut self, port: &mut Port, dev: &Device) -> Result<()> {
        self.settle_with(|target| port.wait_through(dev, target, target))
    }

    fn settle_with(&mut self, wait: impl FnOnce(u64) -> Result<Instant>) -> Result<()> {
        let drained = if self.observed < self.published {
            // Even on a late completion wait_through retains all mappings
            // until the original binding has reached at least this target.
            wait(self.published).map(|_| ())
        } else {
            Ok(())
        };
        self.observed = self.published;
        self.ring.clear();
        self.reserved = 0;
        drained
    }

    pub(in crate::runtime) fn issue(
        &mut self,
        port: &mut Port,
        dev: &Device,
        words: &[u32],
        increments: u32,
    ) -> Result<(Instant, Duration)> {
        let bytes = std::mem::size_of_val(words);
        let (need, target) = self.required(bytes, increments)?;
        if need > self.observed {
            let start = Instant::now();
            self.stats.credit_waits += 1;
            self.stats.full_drains += u32::from(need == self.published);
            self.wait(port, dev, need)?;
            self.stats.credit_wait += start.elapsed();
        }
        self.ring.try_reserve(1)?;
        let timing = port.publish(dev, words)?;
        self.record(target, bytes);
        Ok(timing)
    }
}

/// Entirely encoded before LAUNCH. Partial observations free CG credits,
/// and only whole retired batches free command bytes. Never block on one
/// card while a peer may still need a publication to release its wait.
pub(in crate::runtime) struct ExchangeQueue {
    batches: Vec<(Vec<u32>,u32)>,
    credits: Credits,
    next: usize,
    empty_refills: u32,
}

impl ExchangeQueue {
    pub(in crate::runtime) fn new(state: CompletionGroupInfoV3, mut pi: u32, alignment: u32,
        batches: Vec<(Vec<u32>,u32)>, expected: u32) -> Result<Self> {
        let mut credits = Credits::new(state)?;
        let mut count = 0u32;
        for (words,n) in &batches {
            let bytes = std::mem::size_of_val(words.as_slice());
            pi = ring_parts(pi,bytes,alignment)?.2;
            credits.required(bytes,*n)?;
            count = count.checked_add(*n).ok_or("exchange batch count overflow")?;
        }
        // u64::MAX is the unknown-target sentinel on terminal teardown.
        if count==0 || count!=expected || state.current_value.saturating_add(count.into())==u64::MAX {
            return Err("invalid exchange publication count or final target".into());
        }
        credits.ring.try_reserve(batches.len())?;
        Ok(Self {batches,credits,next:0,empty_refills:0})
    }

    pub(in crate::runtime) fn pending(&self) -> bool { self.next < self.batches.len() }

    pub(in crate::runtime) fn stats(&self) -> (u32,u32,u32,usize) {
        let s = &self.credits.stats;
        (s.submissions,self.empty_refills,s.peak_credits,s.peak_ring_bytes)
    }

    pub(in crate::runtime) fn published(&self) -> u64 { self.credits.published() }

    fn observe(&mut self, now: CompletionGroupInfoV3) -> Result<()> {
        self.credits.observe(now,self.credits.observed())
    }

    fn ready(&self) -> Result<Option<(u64,usize)>> {
        let Some((words,n)) = self.batches.get(self.next) else { return Ok(None) };
        let bytes = std::mem::size_of_val(words.as_slice());
        let (need,target) = self.credits.required(bytes,*n)?;
        Ok((need<=self.credits.observed()).then_some((target,bytes)))
    }

    // Call the same publication path in the packet model. Install the
    // unknown sentinel before entering the driver, including on refills.
    pub(in crate::runtime) fn issue_ready(&mut self, active: &mut Option<u64>,
        publish: impl FnOnce(&[u32]) -> Result<()>) -> Result<bool> {
        let Some((target,bytes)) = self.ready()? else { return Ok(false) };
        *active = Some(u64::MAX);
        publish(&self.batches[self.next].0)?;
        if self.next!=0 && self.credits.observed()==self.published() { self.empty_refills+=1; }
        self.credits.record(target,bytes);
        self.next+=1;
        *active = Some(target);
        Ok(true)
    }

    pub(in crate::runtime) fn try_publish(&mut self, port: &mut Port, dev: &Device,
        active: &mut Option<u64>) -> Result<bool> {
        if self.pending() && self.ready()?.is_none() {
            let mut now = CompletionGroupInfoV3::default();
            // SAFETY: the joined session owns this CG. Read one bounded
            // snapshot. A blocking wait could deadlock another card.
            check("exchange CG info", unsafe { (dev.api.scal_completion_group_get_infoV3)(port.cg,&mut now) })?;
            self.observe(now)?;
            // Do not recycle command storage before the completion
            // observation is ordered against the next host ring write.
            fence(Ordering::SeqCst);
        }
        self.issue_ready(active,|words| port.publish(dev,words).map(|_| ()))
    }

    pub(in crate::runtime) fn model_progress(&mut self, completed: u64) -> Result<()> {
        let mut state = self.credits.initial;
        state.current_value = completed;
        self.observe(state)
    }
}

impl Session {
    pub(in crate::runtime) fn stream_compute(
        &mut self,
        batches: Vec<(Vec<u32>, u32)>,
        expected: u32,
    ) -> Result<(Timing, StreamStats)> {
        let port = &mut self.compute;
        let mut credits = Credits::new(port.state)?;
        let target = credits
            .published
            .checked_add(expected.into())
            .ok_or("CG wrap")?;
        let mut pi = port.info.current_pi;
        let mut count = 0u32;
        for (words, n) in &batches {
            let bytes = std::mem::size_of_val(words.as_slice());
            pi = ring_parts(pi, bytes, port.info.submission_alignment)?.2;
            credits.required(bytes, *n)?;
            count = count.checked_add(*n).ok_or("batch count overflow")?;
        }
        if expected == 0 || count != expected {
            return Err("streamed batch count mismatch".into());
        }

        let result = (|| {
            let mut start = None;
            let mut doorbell = Duration::ZERO;
            for (words, n) in batches {
                let (tick, spent) = credits.issue(port, &self.dev, &words, n)?;
                start.get_or_insert(tick);
                doorbell += spent;
            }
            let submitted = start.ok_or("empty stream")?;
            let completed = credits.wait(port, &self.dev, target)?;
            Ok((
                Timing {
                    submitted,
                    completed,
                    doorbell,
                    drained: completed.duration_since(submitted),
                },
                credits.stats,
            ))
        })();
        let drained = credits.settle(port, &self.dev);
        Device::combine(result, drained)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn state(depth: u32, value: u64) -> CompletionGroupInfoV3 {
        CompletionGroupInfoV3 {
            sos_num: depth,
            current_value: value,
            force_order: 1,
            force_order_inc_value: 1,
            ..Default::default()
        }
    }

    #[test]
    fn exchange_prefix_uses_both_budgets_and_preserves_uncertain_target() -> Result<()> {
        let batches = vec![(vec![0;8192],42),(vec![0;8192],42),(vec![0;16],20)];
        let start = state(128,800);
        let mut q = ExchangeQueue::new(start,u32::MAX-63,64,batches.clone(),104)?;
        let mut active=None;
        assert!(q.issue_ready(&mut active,|_| Ok(()))?);
        assert_eq!(active,Some(842));
        // 32 KiB + 32 KiB would leave no spare fetch. Partial CG
        // progress cannot free the first batch's ring reservation.
        q.observe(state(128,841))?;
        assert!(!q.issue_ready(&mut active,|_| panic!("overwritten CCB"))?);
        assert!(q.observe(state(128,840)).is_err());
        assert!(q.observe(state(128,843)).is_err());
        assert!(q.observe(state(127,842)).is_err());
        q.observe(state(128,842))?;
        assert!(q.issue_ready(&mut active,|_| Ok(()))?);
        assert_eq!(q.stats(),(2,1,42,32768));
        assert_eq!(active,Some(884));
        assert!(q.issue_ready(&mut active,|_| Err("doorbell returned after submission".into())).is_err());
        assert_eq!(active,Some(u64::MAX));
        assert_eq!(q.published(),884);
        assert!(ExchangeQueue::new(state(128,u64::MAX-104),0,64,batches.clone(),104).is_err());
        assert!(ExchangeQueue::new(start,0,64,batches.clone(),103).is_err());
        assert!(ExchangeQueue::new(start,1,64,batches,104).is_err());
        Ok(())
    }

    #[test]
    fn a_blocked_exchange_queue_does_not_block_a_peer_refill() -> Result<()> {
        let make = || ExchangeQueue::new(state(128,10),0,64,vec![(vec![0;16],42);5],210);
        let mut queues = [make()?,make()?];
        let mut active = [None;2];
        for _ in 0..4 {
            for (q,t) in queues.iter_mut().zip(&mut active) {
                q.issue_ready(t,|_| Ok(()))?;
            }
        }
        assert_eq!(active,[Some(136);2]);
        queues[1].model_progress(51)?;
        assert!(!queues[0].issue_ready(&mut active[0],|_| panic!("no credits"))?);
        assert!(queues[1].issue_ready(&mut active[1],|_| Ok(()))?);
        assert_eq!(active,[Some(136),Some(178)]);
        assert_eq!(queues[1].stats(),(4,0,127,256));
        Ok(())
    }

    #[test]
    fn three_portions_in_flight_leave_one_credit_and_one_fetch() {
        let mut q = Credits::new(state(128, 800)).unwrap();
        for i in 1..=3 {
            let (need, target) = q.required(8192, 42).unwrap();
            assert_eq!((need, target), (800, 800 + 42 * i));
            q.record(target, 8192);
        }
        assert_eq!(q.required(8192, 42).unwrap(), (841, 968));
        q.observe(state(128, 841), 841).unwrap();
        assert_eq!(q.reserved, 24576);
        q.record(968, 8192);
        assert_eq!(q.stats.peak_credits, 127);
        q.observe(state(128, 923), 883).unwrap();
        assert_eq!(q.reserved, 16384);
        assert_eq!(q.required(AVAILABLE - 8192, 2).unwrap(), (926, 970));
        assert_eq!(q.required(AVAILABLE, 2).unwrap(), (968, 970));
        q.observe(state(128, 968), 968).unwrap();
        assert!(q.ring.is_empty());
        assert_eq!(q.reserved, 0);
    }

    #[test]
    fn settling_waits_once_for_the_last_target_and_reports_a_late_end() {
        for late in [false, true] {
            let mut q = Credits::new(state(128, 40)).unwrap();
            q.record(41, 256);
            q.record(43, 256);
            let mut targets = Vec::new();
            let drained = q.settle_with(|target| {
                targets.push(target);
                if late {
                    return Err("late completion".into());
                }
                Ok(Instant::now())
            });
            assert_eq!(targets, [43]);
            assert_eq!(
                drained.map_err(|e| e.to_string()),
                if late {
                    Err("late completion".into())
                } else {
                    Ok(())
                }
            );
            // Everything has retired in both cases, so nothing is left to wait for.
            assert_eq!((q.observed, q.reserved, q.ring.len()), (43, 0, 0));
            q.settle_with(|_| panic!("waited for a retired target"))
                .unwrap();
        }
    }

    #[test]
    fn ordered_queue_rejects_exhaustion_regression_overshoot_and_drift() {
        assert!(Credits::new(state(1, 0)).is_err());
        for unsupported in [
            CompletionGroupInfoV3 {
                is_direct_mode: 1,
                ..state(128, 0)
            },
            CompletionGroupInfoV3 {
                num_slave_schedulers: 1,
                ..state(128, 0)
            },
        ] {
            assert!(Credits::new(unsupported).is_err());
        }
        assert!(
            Credits::new(CompletionGroupInfoV3 {
                force_order: 0,
                ..state(128, 0)
            })
            .is_err()
        );
        let mut q = Credits::new(state(4, u64::MAX - 2)).unwrap();
        for (bytes, n) in [(0, 1), (AVAILABLE + 1, 1), (4, 0), (4, 4), (4, 3)] {
            assert!(q.required(bytes, n).is_err());
        }
        q.record(u64::MAX - 1, 4);
        for bad in [state(3, u64::MAX - 1), state(4, u64::MAX), state(4, 1)] {
            assert!(q.observe(bad, u64::MAX - 1).is_err());
        }
        assert_eq!(q.reserved, 4);
    }
}
