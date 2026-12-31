// SPDX-License-Identifier: MIT OR Apache-2.0
//! Two ordered flights. The queue lives on the owner's stack and the caller
//! only borrows it, including during unwinding. A forgotten ticket cannot
//! release mappings or make the owner available prematurely.

use super::*;
use crate::runtime::submit::Credits;
use std::collections::VecDeque;

// Compact planning requires the real CG depth to form valid barriers.
// Reject any resulting partition that would need more than one CCB.
pub(super) fn independent_signaling(depth: u32) -> Signaling {
    Signaling::Fused {
        table: None,
        depth,
        policy: Fusion::Independent,
    }
}

pub(super) fn check_single_ccb(graph: &Dag, depth: u32) -> Result<()> {
    // The other bank may be sampled while this flight is executing.
    // A device-retired bank passes through five and 261 on its way back
    // to zero, violating the monotone in-flight counter bound.
    if graph.edma_workers() != 0 && graph.edma_counters() == [0; 2] {
        return Err(packets::PacketError::Sync.into());
    }
    if !graph.windows.is_empty() || graph.increments() == 0 || graph.increments() >= depth {
        return Err(packets::PacketError::Completion.into());
    }
    Ok(())
}

/// Distinct, privately configured SM2 counters and monitor rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlightBank {
    A,
    B,
}

impl FlightBank {
    fn base(self) -> usize {
        if self == Self::A { 0 } else { 4 }
    }
}

/// An immutable single-CCB program bound to a specific bank. Only the
/// scoped queue can execute it, so ordinary runs cannot use the wrong SOBs.
pub struct PreparedFlight {
    bank: FlightBank,
    program: PreparedDag,
    accesses: Vec<(Span, bool)>,
}

impl PreparedFlight {
    pub fn bank(&self) -> FlightBank {
        self.bank
    }

    pub fn increments(&self) -> u32 {
        self.program.increments()
    }

    pub fn counters(&self) -> [u32; 2] {
        self.program.counters()
    }

    pub fn edma_counter(&self) -> u32 {
        self.program.edma_counter()
    }

    pub fn edma_counters(&self) -> [u32; 2] {
        self.program.edma_counters()
    }

    /// Expected packets from this flight's original host image, excluding
    /// padded ranks. Dispatch indices are local to the flight. Call
    /// [`DagSession::verify_flight`] to check the device copy as well.
    pub fn edma_issues(&self) -> Result<Vec<crate::packets::dag::EdmaIssue>> {
        self.program.edma_issues()
    }

    fn targets(&self) -> [u32; 4] {
        let [mme, tpc] = self.counters();
        let [edma0, edma1] = self.edma_counters();
        [mme, tpc, edma0, edma1]
    }
}

/// Opaque owner and monotonically increasing compute CG target. Wait in FIFO order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flight {
    owner: u64,
    target: u64,
}

impl Flight {
    pub fn target(self) -> u64 {
        self.target
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FlightReport {
    pub bank: FlightBank,
    pub target: u64,
    pub counters: [u32; 2],
    /// First eDMA receipt, retained for single-transfer callers.
    pub edma_counter: u32,
    /// Both eDMA receipt values verified before clearing the retired bank.
    pub edma_counters: [u32; 2],
    pub doorbell: Duration,
    /// Host observation, including any intervening work on the calling thread.
    pub submit_to_wait: Duration,
    /// Per-ARC (patched, skipped, passthrough) totals since the last empty
    /// queue. Only sampled when the queue becomes idle on a custom MME session.
    pub mme_totals: Option<(u32, u32, u32)>,
}

/// Host observations for a checked flight. Submission-to-observation spans
/// overlap when two flights are active. Union them before reporting a total.
#[derive(Clone, Copy, Debug)]
pub struct FlightProfile {
    pub report: FlightReport,
    /// Original compute doorbell and the host observation of its CG target.
    pub submitted: Instant,
    pub observed: Instant,
    /// Time spent inside the explicit wait, excluding subsequent checks.
    pub wait: Duration,
    /// Read and validate all private SOBs, including the final zero check.
    pub counters: Duration,
    /// Clear and verify just the retiring bank.
    pub clear_readback: Duration,
    /// Cumulative ARC checks on the last flight. Includes `mme_readback`.
    pub mme_check: Duration,
    pub mme_readback: Duration,
}

struct Pending<'p> {
    plan: &'p PreparedFlight,
    flight: Flight,
    submitted: Instant,
    doorbell: Duration,
}

#[derive(Default, Clone, Copy)]
struct Progress {
    before: Option<[G2cfMmeCtrlV1; 2]>,
    routed: u32,
    stock: u32,
}

impl Progress {
    fn extend(&self, p: &PreparedDag) -> Result<Self> {
        let plan = p.graph.compact_plan();
        let routed = plan.map_or(0, |m| m.compact_wds);
        let stock = plan.map_or_else(|| p.graph.stock_mme_wds(), |m| m.passthrough_wds);
        let routed = self
            .routed
            .checked_add(routed)
            .ok_or("flight WD overflow")?;
        let stock = self.stock.checked_add(stock).ok_or("flight WD overflow")?;
        if plan.is_some_and(|m| !m.resets_wd_seq)
            && self.before.ok_or("missing flight baseline")?[0]
                .wd_seq
                .checked_add(routed)
                .and_then(|n| n.checked_add(stock))
                .is_none()
        {
            return Err("drain before Compact cursor wrap".into());
        }
        Ok(Self {
            routed,
            stock,
            ..*self
        })
    }
}

fn conflicts(accesses: &[(Span, bool)], span: Span, write: bool) -> bool {
    accesses
        .iter()
        .any(|&(other, writes)| (write || writes) && span.overlaps(other))
}

fn compatible(a: &PreparedFlight, b: &PreparedFlight) -> Result<()> {
    if a.bank == b.bank {
        return Err("flight SOB bank already in use".into());
    }
    let x = &a.program;
    let y = &b.program;
    if x.compact_table_id != y.compact_table_id
        || x.graph.compact_plan().map(|m| m.cfg.to_le_bytes())
            != y.graph.compact_plan().map(|m| m.cfg.to_le_bytes())
    {
        return Err("drain before switching active Compact table or configuration".into());
    }
    if b.accesses
        .iter()
        .any(|&(span, write)| conflicts(&a.accesses, span, write))
    {
        return Err("in-flight memory dependency".into());
    }
    Ok(())
}

enum Admission {
    Begin,
    Join,
}

// The owner has validated the program. Only the first flight needs setup.
// A refusal here leaves the existing queue usable.
#[inline]
fn admit(pending: &VecDeque<Pending<'_>>, plan: &PreparedFlight, depth: u32) -> Result<Admission> {
    if plan.program.has_dynamic_bases() {
        return Err("overlapping flights do not support dynamic base registers".into());
    }
    check_single_ccb(&plan.program.graph, depth)?;
    if pending.len() >= 2 {
        return Err("two outstanding flights".into());
    }
    if let Some(front) = pending.front() {
        compatible(front.plan, plan)?;
        Ok(Admission::Join)
    } else {
        Ok(Admission::Begin)
    }
}

#[inline]
fn check_wait(
    state: &ResidentState,
    pending: &VecDeque<Pending<'_>>,
    flight: Flight,
) -> Result<()> {
    state.check_healthy()?;
    if pending.front().map(|p| p.flight) != Some(flight) {
        return Err("foreign, stale or out-of-order flight".into());
    }
    Ok(())
}

#[inline]
fn check_transfer(pending: &VecDeque<Pending<'_>>, span: Span, write: bool) -> Result<()> {
    if pending
        .iter()
        .any(|p| conflicts(&p.plan.accesses, span, write))
    {
        return Err("host transfer overlaps in-flight access".into());
    }
    Ok(())
}

// Both results are already available. An error from the callback never
// short-circuits the drain and takes precedence over a later drain error.
#[inline]
fn scope_result<T>(callback: Result<T>, drain: Result<()>) -> Result<T> {
    let value = callback?;
    drain?;
    Ok(value)
}

fn check_banks(
    raw: [u32; 8],
    bank: FlightBank,
    expected: [u32; 4],
    concurrent: Option<[u32; 4]>,
) -> Result<()> {
    let base = bank.base();
    let other = 4 - base;
    let limit = concurrent.unwrap_or_default();
    if raw[base..base + 4] != expected
        || raw[other..other + 4]
            .iter()
            .zip(limit)
            .any(|(&value, max)| value > max)
    {
        return Err(
            format!("unexpected flight SOBs {raw:?}, bank {bank:?} expected {expected:?}").into(),
        );
    }
    Ok(())
}

/// Available only inside [DagSession::with_flights]. No command, table, H6,
/// profile, allocation, release, reset or close operation is exposed here.
pub struct FlightQueue<'s, 'p> {
    owner: &'s mut DagSession,
    credits: Option<Credits>,
    pending: VecDeque<Pending<'p>>,
    progress: Progress,
}

impl DagSession {
    /// Prepare a bank-specific DAG with the same per-node policy as [Self::prepare].
    /// Use one bank per outstanding program. Both banks may share immutable reads.
    pub fn prepare_flight(
        &mut self,
        bank: FlightBank,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedFlight> {
        self.prepare_flight_with(bank, Signaling::PerNode, bind)
    }

    /// Pair adjacent independent jobs on the selected flight bank, including
    /// a compute eDMA list. Admission checks cover the full paired footprint.
    pub fn prepare_flight_independent(
        &mut self,
        bank: FlightBank,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedFlight> {
        self.state.check_healthy()?;
        self.session.dev.check_chain_pools()?;
        self.prepare_flight_with(
            bank,
            independent_signaling(self.session.compute.state.sos_num),
            bind,
        )
    }

    /// Prepare a bank-specific single-barrier two-bank compute eDMA pipeline.
    /// Uses that bank's 4 private SM2 SOBs (`[MME, TPC, eDMA0, eDMA1]`).
    pub fn prepare_flight_edma_pipeline(
        &mut self,
        bank: FlightBank,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedFlight> {
        self.prepare_fused_flight(bank, Fusion::EdmaPipeline, bind)
    }

    /// Prepare [Self::prepare_pipelined_short] on one flight bank. Ordinary
    /// MME lists reload every register on entry. Each submission must fit
    /// one CCB, and concurrent plans must have disjoint writable footprints.
    pub fn prepare_flight_pipelined_short(
        &mut self,
        bank: FlightBank,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedFlight> {
        self.prepare_fused_flight(bank, Fusion::PipelinedShort, bind)
    }

    fn prepare_fused_flight(
        &mut self,
        bank: FlightBank,
        policy: Fusion,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedFlight> {
        self.state.check_healthy()?;
        self.session.dev.check_chain_pools()?;
        self.prepare_flight_with(
            bank,
            Signaling::Fused {
                table: None,
                depth: self.session.compute.state.sos_num,
                policy,
            },
            bind,
        )
    }

    fn prepare_flight_with(
        &mut self,
        bank: FlightBank,
        signaling: Signaling,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedFlight> {
        self.state.check_healthy()?;
        self.state.clear_carried_idle();
        let nodes = bind(&DagBinder { state: &self.state })?;
        // Validate through the ordinary planner before computing the footprint.
        let program = self.prepare_nodes(&nodes, signaling, Some(bank))?;
        let mut accesses = match packets::dag::flight_accesses(&nodes, &self.state.data_buffers) {
            Ok(ranges) => ranges,
            Err(e) => {
                self.release(program)?;
                return Err(e.into());
            }
        };
        if let Some(plan) = program.graph.compact_plan() {
            // A mixed table also consumes one zero route word per stock WD.
            // These implicit reads have no CompactMme node of their own.
            accesses.extend(
                plan.passthrough_zero_spans
                    .iter()
                    .map(|&span| (span, false)),
            );
        }
        Ok(PreparedFlight {
            bank,
            program,
            accesses,
        })
    }

    pub fn verify_flight(&mut self, plan: &PreparedFlight) -> Result<()> {
        self.verify_program(&plan.program)
    }

    /// Retain flight tables on the G2P1 MME pair while the owner is idle.
    ///
    /// Both banks must be registered to submit them together. Simultaneous
    /// flights still require identical active tables, route bases and flags.
    /// A switch to a different registered profile requires an empty queue.
    /// Use [`Self::evict_compact_profiles`] before replacing the set.
    pub fn install_flight_profiles(&mut self, plans: &[&PreparedFlight]) -> Result<()> {
        let programs: Vec<_> = plans.iter().map(|flight| &flight.program).collect();
        self.install_compact_profiles(&programs)
    }

    pub fn release_flight(&mut self, plan: PreparedFlight) -> Result<()> {
        self.release(plan.program)
    }

    /// Borrow the owner through every published target. Returning early still
    /// drains and verifies all outstanding work. A panic drains and taints it.
    ///
    /// ```compile_fail
    /// use g2cf_exec::runtime::dag::{DagSession, PreparedFlight};
    /// fn release(mut s: DagSession, p: PreparedFlight) {
    ///     s.with_flights(|q| {
    ///         let ticket = q.submit_inflight(&p)?;
    ///         s.release_flight(p)?;
    ///         q.wait_flight(ticket)?;
    ///         Ok(())
    ///     }).unwrap();
    /// }
    /// ```
    pub fn with_flights<'p, T>(
        &mut self,
        f: impl FnOnce(&mut FlightQueue<'_, 'p>) -> Result<T>,
    ) -> Result<T> {
        self.state.check_healthy()?;
        self.settle_uploads(Session::finish_uploads)?;
        // Flights sample the other bank: start from fully verified words.
        self.audit_sobs()?;
        self.state.clear_carried_idle();
        let mut queue = FlightQueue {
            owner: self,
            credits: None,
            pending: VecDeque::with_capacity(2),
            progress: Progress::default(),
        };
        let result = f(&mut queue);
        // Always retire outstanding work. Keep the original submission or
        // callback error even when abort() also latched a session fault.
        let drain = (|| {
            while let Some(front) = queue.pending.front() {
                queue.wait_flight(front.flight)?;
            }
            queue.owner.state.check_healthy()
        })();
        scope_result(result, drain)
    }
}

impl Drop for FlightQueue<'_, '_> {
    fn drop(&mut self) {
        if self.credits.is_some() || !self.pending.is_empty() {
            self.abort();
        }
    }
}

impl<'p> FlightQueue<'_, 'p> {
    fn abort(&mut self) {
        if let Some(mut q) = self.credits.take() {
            let s = &mut self.owner.session;
            // The caller already has the error that led here.
            if let Err(e) = q.settle(&mut s.compute, &s.dev) {
                eprintln!("DagSession flight drain failed: {e}");
            }
        }
        self.pending.clear();
        self.owner.taint_and_restore();
    }

    fn begin(&mut self, p: &PreparedDag) -> Result<()> {
        check_sobs(self.owner.sync.all_counters(), [0; 2])?;
        // The other flight may hold stock descriptors, so restore passthrough
        // even for a first flight without any.
        let before =
            self.owner
                .prepare_mme::<false>(p, None, false, false, &mut RunProfile::default())?;
        self.progress = Progress {
            before,
            ..Default::default()
        };
        // A cursor reset can change both the byte PI and the CG target.
        self.credits = Some(Credits::new(self.owner.session.compute.state)?);
        Ok(())
    }

    /// Enqueue without a host drain. The queue waits only for required CG
    /// or byte credits. Admission failures leave earlier tickets usable.
    /// All concurrent Compact flights share one immutable configuration.
    /// Drain both banks before switching a table or changing a route word
    /// that is read by either flight.
    pub fn submit_inflight(&mut self, plan: &'p PreparedFlight) -> Result<Flight> {
        self.owner.validate_for_execution(&[&plan.program])?;
        let depth = self.owner.session.compute.state.sos_num;
        if let Admission::Begin = admit(&self.pending, plan, depth)? {
            self.begin(&plan.program).inspect_err(|_| self.abort())?;
        }
        let encode = || -> Result<_> {
            Ok((
                self.progress.extend(&plan.program)?,
                self.owner.session.dag_ccb(&plan.program.graph)?.finish()?,
            ))
        };
        let (progress, words) = encode().inspect_err(|_| {
            if self.pending.is_empty() {
                // A checked setup may have completed, but no compute words
                // have been published. Do not leave a phantom active queue.
                self.credits = None;
            }
        })?;
        let s = &mut self.owner.session;
        let q = self.credits.as_mut().ok_or("inactive flight queue")?;
        let (submitted, doorbell) = match q.issue(&mut s.compute, &s.dev, &words, plan.increments())
        {
            Ok(t) => t,
            Err(e) => {
                self.abort();
                return Err(e);
            }
        };
        let flight = Flight {
            owner: self.owner.state.owner_id,
            target: q.published(),
        };
        self.pending.push_back(Pending {
            plan,
            flight,
            submitted,
            doorbell,
        });
        self.progress = progress;
        Ok(flight)
    }

    /// Wait for this ticket, check and clear only its bank. The other bank
    /// may be changing. The last wait also verifies cumulative ARC counters.
    pub fn wait_flight(&mut self, flight: Flight) -> Result<FlightReport> {
        Ok(self.wait_checked::<false>(flight)?.report)
    }

    /// Retire with host-side phase timings. Uses the same checks, commands
    /// and completion targets as [Self::wait_flight].
    pub fn wait_flight_profiled(&mut self, flight: Flight) -> Result<FlightProfile> {
        self.wait_checked::<true>(flight)
    }

    fn wait_checked<const PROFILE: bool>(&mut self, flight: Flight) -> Result<FlightProfile> {
        check_wait(&self.owner.state, &self.pending, flight)?;
        self.retire::<PROFILE>(flight).inspect_err(|_| self.abort())
    }

    fn retire<const PROFILE: bool>(&mut self, flight: Flight) -> Result<FlightProfile> {
        let s = &mut self.owner.session;
        let q = self.credits.as_mut().ok_or("missing flight credits")?;
        let mut stamp = PROFILE.then(Instant::now);
        let mut elapsed = || {
            stamp.as_mut().map_or(Duration::ZERO, |t| {
                let now = Instant::now();
                now.duration_since(std::mem::replace(t, now))
            })
        };
        let end = q.wait(&mut s.compute, &s.dev, flight.target)?;
        let wait = elapsed();
        let pending = self.pending.pop_front().ok_or("missing flight")?;
        let bank = pending.plan.bank;
        let counters = pending.plan.counters();
        let edma_counters = pending.plan.edma_counters();
        let edma_counter = edma_counters[0];
        check_banks(
            self.owner.sync.all_counters(),
            bank,
            pending.plan.targets(),
            self.pending.front().map(|p| p.plan.targets()),
        )?;
        let counter_time = elapsed();
        if self.owner.selective_clear {
            self.owner.sync.clear_changed(
                &s.dev.api,
                bank == FlightBank::B,
                pending.plan.targets(),
            )?;
        } else {
            self.owner.sync.clear_bank(
                &s.dev.api,
                bank == FlightBank::B,
                [edma_counters[0] != 0, edma_counters[1] != 0],
            )?;
        }
        let clear_readback = elapsed();
        let mut mme_totals = None;
        let mut profile = RunProfile::default();
        if self.pending.is_empty() {
            let progress = self.progress;
            let compact = pending
                .plan
                .program
                .graph
                .compact_plan()
                .map(|m| (m.resets_wd_seq, progress.routed, progress.stock));
            // Only the shared total is known, not which flight was refused.
            let passed = progress
                .before
                .zip(compact)
                .map(|(before, c)| pair::Passed {
                    before,
                    resets: c.0,
                    slots: c.1 + c.2,
                    program: None,
                    window: 0,
                });
            let (_, after, spent) =
                self.owner
                    .check_window::<PROFILE>([0; 4], true, false, passed, &mut profile)?;
            match (progress.before, after) {
                (Some(a), Some(b)) => {
                    mme_totals = Some(pair::check_progress(a, b, compact, progress.stock)?);
                }
                (None, None) => {}
                _ => return Err("inconsistent MME flight ownership".into()),
            }
            if progress.before.is_some() {
                profile.mme_check = elapsed().saturating_sub(spent);
            }
            self.credits = None;
        }
        let report = FlightReport {
            bank,
            target: flight.target,
            counters,
            edma_counter,
            edma_counters,
            doorbell: pending.doorbell,
            submit_to_wait: end.duration_since(pending.submitted),
            mme_totals,
        };
        Ok(FlightProfile {
            report,
            submitted: pending.submitted,
            observed: end,
            wait,
            counters: counter_time + profile.counters,
            clear_readback,
            mme_check: profile.mme_check,
            mme_readback: profile.mme_readback,
        })
    }

    fn transfer(&self, buf: ResidentBuffer, offset: u64, len: u64, write: bool) -> Result<Span> {
        let span = self.owner.state.check_data_transfer(buf, offset, len)?;
        check_transfer(&self.pending, span, write)?;
        Ok(span)
    }

    /// Synchronous PDMA into an unreferenced subrange while compute runs.
    pub fn upload_range(&mut self, buf: ResidentBuffer, offset: u64, data: &[u8]) -> Result<()> {
        let span = self.transfer(buf, offset, data.len() as u64, true)?;
        self.owner.state.check_passthrough_upload(span, data)?;
        self.owner
            .session
            .upload_pieces(span, data)
            .inspect_err(|_| self.abort())
    }

    /// Synchronous PDMA from a subrange with no outstanding device writes.
    pub fn download_range(
        &mut self,
        buf: ResidentBuffer,
        offset: u64,
        bytes: u64,
    ) -> Result<Vec<u8>> {
        let span = self.transfer(buf, offset, bytes, false)?;
        self.owner
            .session
            .read_vec(span)
            .map_err(|stop| stop.settle(|| self.abort()))
    }

    /// Like [DagSession::consume_range] for a subrange with no outstanding
    /// device writes. Compute continues while `consume` runs. Its error
    /// leaves the queue and all tickets usable. Its panic unwinds through
    /// [DagSession::with_flights], which drains and taints the session if a
    /// ticket is outstanding, as for any other panic there.
    pub fn consume_range(
        &mut self,
        buf: ResidentBuffer,
        offset: u64,
        bytes: u64,
        consume: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let span = self.transfer(buf, offset, bytes, false)?;
        self.owner
            .session
            .read_pieces(span, consume)
            .map_err(|stop| stop.settle(|| self.abort()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flight_decisions_preserve_the_queue_and_first_refusal() {
        use super::super::tests::{make_state, prepare_offline};
        use crate::packets::dag::EdmaTransfer;
        use crate::tpc::Element;

        let mut state = make_state(4 << 20, MIN_SHARED_BYTES);
        let mut plan = |bank| {
            let mut alloc = || {
                state
                    .alloc_data(Memory::Hbm, 128, CACHE_LINE)
                    .unwrap()
                    .span()
            };
            let (src, dst) = (alloc(), alloc());
            let copy = EdmaTransfer::linear(src, dst, 128, Element::U8).unwrap();
            let node = Node {
                op: Operation::Edma(copy),
                after: vec![],
            };
            PreparedFlight {
                bank,
                program: prepare_offline(&mut state, &[node]).unwrap(),
                accesses: vec![(src, false), (dst, true)],
            }
        };
        let a = plan(FlightBank::A);
        let b = plan(FlightBank::B);
        let ticket = |target| Flight {
            owner: state.owner_id,
            target,
        };
        let entry = |plan, target| Pending {
            plan,
            flight: ticket(target),
            submitted: Instant::now(),
            doorbell: Duration::ZERO,
        };
        let mut pending = VecDeque::new();
        assert!(matches!(admit(&pending, &a, 128), Ok(Admission::Begin)));
        pending.push_back(entry(&a, 1));
        assert!(admit(&pending, &a, 128).is_err());
        assert!(matches!(admit(&pending, &b, 128), Ok(Admission::Join)));
        pending.push_back(entry(&b, 2));
        assert!(
            matches!(admit(&pending, &a, 128), Err(e) if e.to_string() == "two outstanding flights")
        );
        assert!(check_transfer(&pending, a.accesses[0].0, false).is_ok());
        assert!(check_transfer(&pending, b.accesses[1].0, false).is_err());
        assert!(check_wait(&state, &pending, ticket(2)).is_err());
        assert!(check_wait(&state, &pending, ticket(1)).is_ok());
        let stale = ticket(1);
        pending.pop_front();
        assert!(check_wait(&state, &pending, stale).is_err());
        assert!(check_wait(&state, &pending, ticket(2)).is_ok());
        state.taint();
        assert_eq!(
            check_wait(&state, &pending, stale).unwrap_err().to_string(),
            state.check_healthy().unwrap_err().to_string()
        );
        let both = scope_result::<()>(Err("callback".into()), Err("drain".into()));
        assert_eq!(both.unwrap_err().to_string(), "callback");
        assert!(scope_result(Ok(()), Err("drain".into())).is_err());
    }

    #[test]
    fn simultaneous_banks_reject_wrong_or_unowned_counts() {
        for bank in [FlightBank::A, FlightBank::B] {
            let mut raw = [0; 8];
            let base = bank.base();
            raw[base..base + 4].copy_from_slice(&[2, 24, 5, 5]);
            let ours = [2, 24, 5, 5];
            let theirs = Some([2, 0, 10, 5]);
            raw[4 - base] = 1;
            raw[4 - base + 2] = 9;
            raw[4 - base + 3] = 5;
            check_banks(raw, bank, ours, theirs).unwrap();
            assert!(check_banks(raw, bank, ours, None).is_err());
            assert!(check_banks(raw, bank, [2, 23, 5, 5], theirs).is_err());
            assert!(check_banks(raw, bank, [2, 24, 0, 5], theirs).is_err());
            assert!(check_banks(raw, bank, [2, 24, 5, 0], theirs).is_err());
            for i in 0..8 {
                let mut bad = raw;
                bad[i] = u32::MAX;
                assert!(check_banks(bad, bank, ours, theirs).is_err());
            }
        }
    }

    #[test]
    fn implicit_stock_words_are_reads_and_must_remain_zero() {
        let routes = Arena::sram(crate::arena::SRAM_BYTES)
            .unwrap()
            .backing()
            .subspan(0, 16)
            .unwrap();
        let stock = routes.subspan(4, 8).unwrap();
        let reserved = [stock];
        let reads = [(stock, false)];
        let mut data = [0x55; 16];
        data[4..12].fill(0);
        check_reserved_words(routes, &data, &reserved).unwrap();
        for i in 0..16 {
            let one = routes.subspan(i, 1).unwrap();
            let implicit = (4..12).contains(&i);
            assert_eq!(conflicts(&reads, one, true), implicit);
            assert!(!conflicts(&reads, one, false));
            assert_eq!(
                check_reserved_words(one, &[1], &reserved).is_err(),
                implicit
            );
            check_reserved_words(one, &[0], &reserved).unwrap();
        }
        data[11] = 1;
        assert!(check_reserved_words(routes, &data, &reserved).is_err());
        check_reserved_words(routes, &data, &[]).unwrap();
    }

    #[test]
    fn writer_replay_is_checked_against_all_live_zero_ranges() {
        let b = Arena::sram(crate::arena::SRAM_BYTES).unwrap().backing();
        let outer = b.subspan(0, 256).unwrap();
        let inner = b.subspan(64, 64).unwrap();
        // Rewritten scratch and output updates count their bytes once.
        for repeated in [vec![inner, outer], vec![outer, outer], vec![outer, inner]] {
            let once = disjoint_route_writes(repeated).unwrap();
            assert_eq!(once.iter().map(|s| s.bytes()).sum::<u64>(), 256);
            assert!(Span::disjoint(&once) && once.iter().all(|s| outer.contains(*s)));
        }
        let (left, right) = (b.subspan(0, 96).unwrap(), b.subspan(64, 192).unwrap());
        assert_eq!(
            *disjoint_route_writes(vec![right, left]).unwrap(),
            [left, b.subspan(96, 160).unwrap()]
        );
        let following = b.subspan(256, 16).unwrap();
        let ordered = disjoint_route_writes(vec![following, outer]).unwrap();
        assert_eq!(*ordered, [outer, following]);
        assert!(overlaps_reserved(&ordered, &[b.subspan(192, 4).unwrap()]));
        let writes = [b.subspan(0, 128).unwrap(), b.subspan(256, 128).unwrap()];
        for first in 0..512u64 {
            for len in [1, 4, 128, 512] {
                let reserved = [b.subspan(first, len).unwrap()];
                let oracle = writes.iter().any(|w| w.overlaps(reserved[0]));
                assert_eq!(overlaps_reserved(&writes, &reserved), oracle);
                assert!(!overlaps_reserved(&[], &reserved));
            }
        }
        assert!(!overlaps_reserved(&writes, &[]));
    }

    #[test]
    fn flight_range_conflicts_are_directional_and_bound_both_ends() {
        let pool = Arena::sram(crate::arena::SRAM_BYTES).unwrap().backing();
        let b = pool.subspan(1024, 256).unwrap();
        let accesses = [(b, false), (pool.subspan(2048, 256).unwrap(), true)];
        assert!(!conflicts(&accesses, b, false));
        assert!(conflicts(&accesses, b, true));
        assert!(conflicts(&accesses, pool.subspan(1023, 2).unwrap(), true));
        assert!(!conflicts(
            &accesses,
            pool.subspan(1280, 768).unwrap(),
            true
        ));
        assert!(conflicts(&accesses, pool.subspan(2303, 2).unwrap(), false));
    }

    #[test]
    fn dynamic_base_flight_is_refused_by_admit() {
        use super::super::tests::make_state;
        use crate::packets::dag::{DynamicBaseLayout, DynamicBaseSlot, EdmaTransfer};
        use crate::tpc::Element;

        let mut state = make_state(4 << 20, MIN_SHARED_BYTES);
        let slots = [DynamicBaseSlot::hbm_128(16384).unwrap()];
        let mut reserved = state.hbm.segment_spans();
        reserved.push(state.h6_reserved);
        reserved.push(state.h6_readback);
        reserved.push(state.shared.backing);
        let layout = DynamicBaseLayout::new(&slots, &reserved).unwrap();
        let src = layout.subspan(0, 0, 8192).unwrap();
        let dst = layout.subspan(0, 8192, 8192).unwrap();
        let node = Node {
            op: Operation::Edma(EdmaTransfer::linear(src, dst, 8192, Element::U8).unwrap()),
            after: vec![],
        };
        let sync = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24).unwrap();
        let (first, pages, graph, shared) = state
            .plan_dag_with_options(
                &GraphNodes::plain(&[node]),
                &sync,
                Signaling::PerNode,
                false,
                EarlyEnd::Never,
                Some(&layout),
            )
            .unwrap();
        let program = state
            .commit_prepared_with_table(first, pages, graph, shared)
            .unwrap();
        let flight = PreparedFlight {
            bank: FlightBank::A,
            program,
            accesses: vec![(src, false), (dst, true)],
        };
        let pending = VecDeque::new();
        let err = admit(&pending, &flight, 128).err().unwrap();
        assert!(
            err.to_string().contains("dynamic base registers"),
            "unexpected error: {err}"
        );
    }
}

#[cfg(test)]
mod traces;
