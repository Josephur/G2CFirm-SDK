// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checked Mode 1 repeated/strided/gated ring submission, bracketed 8-counter
//! retirement verification, peer-worker WRCOMP gate driver, and drop-safe
//! cancellation/retention guard.

use super::{
    DATA_BYTES, Device, GATE_SLOT, GATE_SOB, HBM_GATE_DST_OFF, HBM_GATE_GUARD_OFF, MODE, PAGE,
    RECEIPT_SLOT, RECEIPT_SOB, RepeatStorage, Result, Role, SEQ, Worker, p, stable,
};
use crate::pdma::{ControlPublication, Retirement, RingBuilder, RingFlight};
use g2cf_proto::pdma::{Ctrl, Desc, Direction, Ring};
use std::{
    io::Write,
    sync::atomic::{Ordering, fence},
    time::{Duration, Instant},
};

const WAIT: Duration = super::super::WAIT;
const GATE_FILL_PATTERN: u64 = 0x5a5a_5a5a_5a5a_5a5a;

pub(super) const fn peer_role(role: Role) -> Role {
    match role {
        Role::Rx => Role::Tx,
        Role::Tx => Role::Rx,
    }
}

/// Complete specification of one Mode 1 ring flight derived from a validated
/// `Ring` and pre-launch `Ctrl` snapshot.
#[derive(Debug)]
pub(super) struct FlightSpec {
    pub flight: RingFlight,
    pub role: Role,
    pub seq: u32,
    pub before: Ctrl,
    pub count: u32,
    pub repeat: u32,
    pub fragments: u32,
    pub comp_slot: usize,
    pub comp_sob: u32,
    pub gated: bool,
    pub last_bytes: u32,
    pub last_source: u32,
}

impl FlightSpec {
    pub(super) fn from_ring(
        role: Role,
        before: Ctrl,
        ring: &Ring,
        comp_slot: usize,
        cmd: ControlPublication,
    ) -> Result<Self> {
        let flight = RingFlight::from_publication(role, &before, ring, cmd)
            .map_err(|e| format!("PDMA {role:?} flight budget {e:?}"))?;
        let comp_sob = match comp_slot {
            RECEIPT_SLOT => RECEIPT_SOB,
            GATE_SLOT => GATE_SOB,
            _ => return Err("PDMA repeat invalid completion slot".into()),
        };
        let count = ring.count;
        let fragments = ring
            .chunks_per_repeat()
            .map_err(|e| format!("PDMA repeat chunks_per_repeat {e:?}"))?;
        // RingFlight has already checked that all descriptors share a SOB.
        if ring.entry[0].sob != comp_sob {
            return Err("PDMA repeat descriptor SOB mismatch".into());
        }
        let gated = ring.gate != 0;
        if gated && (comp_slot != RECEIPT_SLOT || ring.gate != GATE_SOB + 1) {
            return Err("PDMA repeat gate SOB outside dedicated slot".into());
        }
        let last = ring.entry[count as usize - 1];
        let last_source = ((count - 1) << 16)
            | ((last.flags & p::DESC_DIR_MASK) << 8)
            | if last.is_memset() { 2 } else { 1 };
        Ok(Self {
            role,
            seq: ring.seq,
            before,
            count,
            repeat: ring.repeat,
            fragments,
            flight,
            comp_slot,
            comp_sob,
            gated,
            last_bytes: last.bytes,
            last_source,
        })
    }

    pub(super) fn expected_sob_after(&self, repeats: u32) -> Result<u32> {
        self.flight
            .expected_receipt(repeats)
            .ok_or_else(|| "PDMA repeat SOB target out of bounds".into())
    }
}

/// Allowed physical counter bounds for the single peer slot when the peer
/// worker is driving `GATE_SOB` while the target worker may advance by at most
/// one gated repeat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CounterExpectation {
    /// Expected gate counter (`None` accepts any `<= GATE_CANCEL_TICKET` during
    /// drop recovery after a failed peer cancel).
    pub gate_value: Option<u32>,
    /// Allowed range for the non-`comp_slot` peer slot (`RECEIPT_SLOT` when
    /// `comp_slot == GATE_SLOT`). For all data flights this is `None`, forcing
    /// exact equality on all 8 counters.
    pub peer_receipt_range: Option<(u32, u32)>,
}

/// Classification of one bracketed `(a, counters, b)` hardware observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Observation {
    /// Physically retired with exact expected repeat count and all 8 counters.
    CompletedExact {
        repeats: u32,
        ops: u32,
        chunks: u32,
        counters: [u32; 8],
    },
    /// Physically retired cleanly at a valid prefix `repeats`, so DMA buffers
    /// are safe to release, but `repeats` or `gate` did not match expectation.
    CompletedUnexpected {
        repeats: u32,
        ops: u32,
        chunks: u32,
        counters: [u32; 8],
    },
    /// Physically stopped with zero DMA in flight (pre-issue refusal or
    /// gate-boundary fault at prefix `repeats`). Safe to release DMA buffers,
    /// caller receives an error.
    RefusedAtPrefix {
        repeats: u32,
        fault: u32,
        detail: u32,
        aux: u32,
        counters: [u32; 8],
    },
    /// In progress or unproven (fault mid-DMA, trap, torn Ctrl, or physical
    /// counter mismatch). Caller MUST keep all DMA buffers pinned!
    Unproven,
}

fn non_comp_counters_valid(
    spec: &FlightSpec,
    seen: [u32; 8],
    expect: CounterExpectation,
    require_exact_gate: bool,
) -> bool {
    // Slots 0..=5 belong to other roles (or are reserved idle) and must ALWAYS be 0.
    if seen[..6] != [0; 6] {
        return false;
    }
    if spec.comp_slot == RECEIPT_SLOT {
        if !spec.gated {
            return seen[GATE_SLOT] == 0;
        }
        if let Some(g) = expect.gate_value {
            if require_exact_gate && seen[GATE_SLOT] != g {
                return false;
            }
            if !require_exact_gate && seen[GATE_SLOT] > p::GATE_CANCEL_TICKET {
                return false;
            }
        } else if seen[GATE_SLOT] > p::GATE_CANCEL_TICKET {
            return false;
        }
        true
    } else {
        // Peer gate-driver flight: comp_slot == GATE_SLOT, peer slot == RECEIPT_SLOT.
        match expect.peer_receipt_range {
            Some((lo, hi)) => (lo..=hi).contains(&seen[RECEIPT_SLOT]),
            None => false,
        }
    }
}

/// Read all private counters between the two control snapshots. Only a
/// gate driver's peer can legitimately progress during the observation.
pub(super) fn classify_observation(
    spec: &FlightSpec,
    first: &Ctrl,
    settled: &Ctrl,
    seen: [u32; 8],
    expected_repeats: Option<u32>,
    expect: CounterExpectation,
) -> Observation {
    let Some(receipt) =
        spec.flight
            .confirm_receipt(first, spec.comp_sob, seen[spec.comp_slot], settled)
    else {
        return Observation::Unproven;
    };
    if !non_comp_counters_valid(spec, seen, expect, false) {
        return Observation::Unproven;
    }
    let repeats = receipt.repeats;
    let ops = receipt.completed_ops;
    let chunks = receipt.issued_chunks;
    match receipt.status {
        Retirement::RetiredClean { .. } => {
            let gate_ok = non_comp_counters_valid(spec, seen, expect, true);
            if gate_ok && expected_repeats.is_none_or(|want| repeats == want) {
                Observation::CompletedExact {
                    repeats,
                    ops,
                    chunks,
                    counters: seen,
                }
            } else {
                Observation::CompletedUnexpected {
                    repeats,
                    ops,
                    chunks,
                    counters: seen,
                }
            }
        }
        Retirement::RefusedNoInflight { fault, detail, aux } => Observation::RefusedAtPrefix {
            repeats,
            fault,
            detail,
            aux,
            counters: seen,
        },
        Retirement::InProgress | Retirement::UnsafeKeepPinned { .. } => Observation::Unproven,
    }
}

/// Classification of an intermediate step observation while waiting for
/// iteration `step_k` (`completed_repeats = step_k + 1`) of a multi-ticket
/// gated ring to settle before advancing `GATE_SOB`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StepStatus {
    Waiting,
    Settled,
    /// Target already became terminal (faulted or retired early) or exceeded
    /// its single-step budget; caller must transition immediately to drain/cancel.
    Abort,
}

pub(super) fn classify_step(
    spec: &FlightSpec,
    step_k: u32,
    a: &Ctrl,
    seen: [u32; 8],
    b: &Ctrl,
) -> StepStatus {
    if !stable(*a, *b) {
        return StepStatus::Waiting;
    }
    // The two stable reads must describe the original in-progress
    // publication. In particular, a trap, a page swap or a foreign
    // queue update cannot turn into a ticket for the next iteration.
    if !spec.gated
        || step_k >= spec.repeat
        || !b.is_ready_for(spec.role)
        || spec.flight.confirm(a, b) != Retirement::InProgress
    {
        return StepStatus::Abort;
    }
    let want_repeats = step_k + 1;
    let Some(want_ops) = want_repeats.checked_mul(spec.count) else {
        return StepStatus::Abort;
    };
    let Some(want_chunks) = want_repeats.checked_mul(spec.fragments) else {
        return StepStatus::Abort;
    };
    let Ok(want_sob) = spec.expected_sob_after(want_repeats) else {
        return StepStatus::Abort;
    };
    let Some(done_ops) = b.completed_ops.checked_sub(spec.before.completed_ops) else {
        return StepStatus::Abort;
    };
    let Some(done_chunks) = b.issued_chunks.checked_sub(spec.before.issued_chunks) else {
        return StepStatus::Abort;
    };
    if seen[..6] != [0; 6]
        || seen[GATE_SLOT] != want_repeats
        || done_ops > want_ops
        || done_chunks > want_chunks
        || seen[RECEIPT_SLOT] > want_sob
    {
        return StepStatus::Abort;
    }
    if done_ops == want_ops
        && done_chunks == want_chunks
        && b.last_sob == spec.comp_sob
        && b.last_bytes == spec.last_bytes
        && b.last_source == spec.last_source
        && seen[RECEIPT_SLOT] == want_sob
    {
        StepStatus::Settled
    } else {
        StepStatus::Waiting
    }
}

/// Hardware/emulator abstraction allowing the exact live submission, gate
/// stepping, drop cancellation, and retirement verification logic to execute
/// deterministically offline in unit tests.
pub(super) trait OwnerBackend {
    fn host_dev_addr(&self) -> u64;
    fn hbm_dev_addr(&self) -> u64;
    fn gate_host_dev_addr(&self) -> u64;
    fn page_core_addr(&self, role: Role) -> u32;

    fn last_ctrl(&self, role: Role) -> Ctrl;
    fn set_last_ctrl(&mut self, role: Role, ctrl: Ctrl);

    fn read_ctrl(&self, role: Role) -> Ctrl;
    fn write_mode_words(&mut self, role: Role, words: [u32; 4]);
    fn publish_seq(&mut self, role: Role, seq: u32);

    fn write_and_verify_ring_page(&mut self, role: Role, ring: &Ring) -> Result<()>;
    fn verify_ring_page(&self, role: Role, ring: &Ring) -> Result<()>;

    fn all_counters(&self) -> [u32; 8];
    fn clear_bank1(&mut self, gate_val: u32, receipt_val: u32) -> Result<()>;

    fn put_host(&mut self, data: &[u8]) -> Result<()>;
    fn verify_host(&self, expected: &[u8]) -> Result<()>;
    fn init_gate_scratch(&mut self) -> Result<()>;

    fn poll_yield(&mut self, late: bool);

    fn wait_limit(&self) -> Duration {
        WAIT
    }

    /// Only the simulation may bound the unproven-completion loop.
    #[cfg(test)]
    fn max_unproven_polls(&self) -> Option<usize> {
        None
    }

    /// Optional test hook invoked when `FlightGuard::drop` triggers gate cancel.
    #[cfg(test)]
    fn note_drop_cancel(&mut self, _role: Role, _succeeded: bool) {}
}

/// Live HL-225 owner over `Workers::Pair` and `RepeatStorage`.
pub(super) struct LiveOwner<'a> {
    dev: &'a Device,
    tx: Worker,
    rx: Worker,
    storage: RepeatStorage,
}

impl<'a> LiveOwner<'a> {
    pub(super) fn new(
        dev: &'a Device,
        tx: Worker,
        rx: Worker,
        storage: RepeatStorage,
    ) -> Result<Self> {
        if tx.role != Role::Tx || rx.role != Role::Rx {
            return Err("PDMA repeat owner role mismatch".into());
        }
        let mut owner = Self {
            dev,
            tx,
            rx,
            storage,
        };
        owner.init_gate_scratch()?;
        Ok(owner)
    }

    fn worker(&self, role: Role) -> &Worker {
        match role {
            Role::Tx => &self.tx,
            Role::Rx => &self.rx,
        }
    }

    fn worker_mut(&mut self, role: Role) -> &mut Worker {
        match role {
            Role::Tx => &mut self.tx,
            Role::Rx => &mut self.rx,
        }
    }
}

impl OwnerBackend for LiveOwner<'_> {
    fn host_dev_addr(&self) -> u64 {
        self.storage.data.bounce.info.device_address
    }

    fn hbm_dev_addr(&self) -> u64 {
        self.storage.data.hbm
    }

    fn gate_host_dev_addr(&self) -> u64 {
        self.storage.gate_host.info.device_address
    }

    fn page_core_addr(&self, role: Role) -> u32 {
        self.storage.page(role).info.core_address
    }

    fn last_ctrl(&self, role: Role) -> Ctrl {
        self.worker(role).last
    }

    fn set_last_ctrl(&mut self, role: Role, ctrl: Ctrl) {
        self.worker_mut(role).last = ctrl;
    }

    fn read_ctrl(&self, role: Role) -> Ctrl {
        Ctrl::from_words(self.worker(role).map.read(p::CTRL_OFFSET))
    }

    fn write_mode_words(&mut self, role: Role, words: [u32; 4]) {
        self.worker(role).map.write(MODE, &words);
    }

    fn publish_seq(&mut self, role: Role, seq: u32) {
        self.worker(role).map.publish(SEQ, seq);
    }

    fn write_and_verify_ring_page(&mut self, role: Role, ring: &Ring) -> Result<()> {
        super::super::command_page(self.storage.page(role), ring, true)
    }

    fn verify_ring_page(&self, role: Role, ring: &Ring) -> Result<()> {
        super::super::command_page(self.storage.page(role), ring, false)
    }

    fn all_counters(&self) -> [u32; 8] {
        self.storage.data.sync.all_counters()
    }

    fn clear_bank1(&mut self, gate_val: u32, receipt_val: u32) -> Result<()> {
        self.storage
            .data
            .sync
            .clear_changed(&self.dev.api, true, [0, 0, gate_val, receipt_val])
    }

    fn put_host(&mut self, data: &[u8]) -> Result<()> {
        self.storage.data.put_host(data)
    }

    fn verify_host(&self, expected: &[u8]) -> Result<()> {
        self.storage.data.verify_host(expected)
    }

    fn init_gate_scratch(&mut self) -> Result<()> {
        let ptr = self.storage.gate_host.info.host_address.cast::<u32>();
        for i in 0..(PAGE as usize / 4) {
            let word = (GATE_FILL_PATTERN as u32) ^ (i as u32);
            // SAFETY: validated aligned 4 KiB dedicated scratch page.
            unsafe { ptr.add(i).write_volatile(word) };
        }
        fence(Ordering::SeqCst);
        Ok(())
    }

    fn poll_yield(&mut self, late: bool) {
        if late {
            std::thread::sleep(Duration::from_millis(2));
        } else {
            std::hint::spin_loop();
        }
    }
}

/// Exact retirement report returned to callers on verified completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CompletedFlight {
    pub ctrl: Ctrl,
    pub repeats: u32,
    pub ops: u32,
    pub chunks: u32,
    pub counters: [u32; 8],
}

/// Gate schedule for one Mode 1 submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GatePlan {
    /// Ungated (`ring.gate == 0`).
    None,
    /// Gate pre-set to `1` BEFORE publish (`repeat == 1`, zero concurrent stepping).
    PreSetSingle,
    /// Gate pre-set to `GATE_CANCEL_TICKET (32767)` BEFORE publish (zero-work early cancel).
    PreSetCancel,
    /// Ordered step-by-step tickets `1 -> 2 -> ... -> repeat` (full completion).
    OrderedAll,
    /// Ordered prefix `1 -> ... -> prefix`, then `GATE_CANCEL_TICKET (32767)` at `k = prefix`.
    OrderedCancelAfter(u32),
}

/// Build the dedicated 1-descriptor peer scratch ring that increments
/// `GATE_SOB` (`slot 6`) from `cur_gate` to `next_gate` via `WRCOMP`.
/// Its windows cover ONLY the dedicated scratch pages, strictly disjoint from
/// `DATA_BYTES` and `bounce`.
pub(super) fn build_gate_driver_ring(
    driver_role: Role,
    seq: u32,
    hbm_base: u64,
    gate_host_dev: u64,
    cur_gate: u32,
    next_gate: u32,
) -> Result<Ring> {
    if next_gate <= cur_gate || next_gate > p::SOB_VAL_MAX {
        return Err("invalid PDMA gate transition".into());
    }
    let delta = next_gate - cur_gate;
    let hbm_scratch_base = hbm_base
        .checked_add(u64::from(HBM_GATE_GUARD_OFF))
        .ok_or("gate scratch HBM overflow")?;
    let hbm_dst = hbm_base
        .checked_add(u64::from(HBM_GATE_DST_OFF))
        .ok_or("gate scratch HBM dst overflow")?;
    let mut builder = RingBuilder::new(driver_role, seq)
        .hbm_window(hbm_scratch_base, 2 * PAGE, 128)
        .initial_sob(cur_gate)
        .repeat(1)
        .chunk_bytes(0);
    let desc = match driver_role {
        Role::Rx => Desc {
            src: GATE_FILL_PATTERN,
            dst: hbm_dst,
            bytes: 128,
            flags: Desc::make_flags(Direction::Dev2Dev, true, false, 0),
            sob: GATE_SOB,
            delta,
        },
        Role::Tx => {
            builder = builder.host_window(gate_host_dev, PAGE, 128);
            Desc {
                src: gate_host_dev,
                dst: hbm_dst,
                bytes: 128,
                flags: Desc::make_flags(Direction::Host2Dev, false, false, 0),
                sob: GATE_SOB,
                delta,
            }
        }
    };
    builder
        .push(desc)
        .and_then(|b| b.build())
        .map_err(|e| format!("PDMA gate driver preflight {e:?}").into())
}

fn counters_match_pre_publish(
    counters: [u32; 8],
    expected_idle: [u32; 8],
    peer_receipt_range: Option<(u32, u32)>,
) -> bool {
    if counters[..6] != expected_idle[..6] || counters[GATE_SLOT] != expected_idle[GATE_SLOT] {
        return false;
    }
    match peer_receipt_range {
        Some((lo, hi)) => (lo..=hi).contains(&counters[RECEIPT_SLOT]),
        None => counters[RECEIPT_SLOT] == expected_idle[RECEIPT_SLOT],
    }
}

/// Stage command page and `MODE..default_chunk` words and verify readback
/// BEFORE publishing `SEQ`. Any error here leaves `SEQ` untouched and returns
/// immediately with zero live hang.
fn stage_ring_pre_publish<B: OwnerBackend>(
    backend: &mut B,
    role: Role,
    ring: &Ring,
    comp_slot: usize,
    expected_idle_counters: [u32; 8],
    peer_receipt_range: Option<(u32, u32)>,
) -> Result<FlightSpec> {
    let before = backend.read_ctrl(role);
    let last = backend.last_ctrl(role);
    if !stable(before, last) {
        return Err(format!("PDMA {role:?} control changed before launch").into());
    }
    let counters = backend.all_counters();
    if !counters_match_pre_publish(counters, expected_idle_counters, peer_receipt_range) {
        return Err(format!(
            "PDMA {role:?} unexpected SM2 counters {counters:?}, expected {expected_idle_counters:?} range {peer_receipt_range:?}"
        )
        .into());
    }
    let seq = before
        .ack
        .checked_add(1)
        .ok_or("PDMA generation exhausted")?;
    if ring.seq != seq {
        return Err(format!("PDMA {role:?} ring seq {} != expected {seq}", ring.seq).into());
    }
    let addr = backend.page_core_addr(role);
    let cmd = ControlPublication::ring_submit(seq, addr, before.default_chunk)
        .map_err(|e| format!("PDMA {role:?} publication {e:?}"))?;
    let spec = FlightSpec::from_ring(role, before, ring, comp_slot, cmd)?;
    backend.write_and_verify_ring_page(role, ring)?;
    let mode_words = [cmd.mode, cmd.ring_addr, cmd.ring_bytes, cmd.default_chunk];
    backend.write_mode_words(role, mode_words);
    let mut staged = before;
    staged.mode = cmd.mode;
    staged.ring_addr = cmd.ring_addr;
    staged.ring_bytes = cmd.ring_bytes;
    staged.default_chunk = cmd.default_chunk;
    let after_stage = backend.read_ctrl(role);
    if !stable(staged, after_stage)
        || !counters_match_pre_publish(
            backend.all_counters(),
            expected_idle_counters,
            peer_receipt_range,
        )
    {
        return Err(format!("PDMA {role:?} control staging changed before SEQ publish").into());
    }
    Ok(spec)
}

/// Active flight guard. Once `publish_seq` has been called, `FlightGuard`
/// guarantees:
/// 1. DMA buffers are NEVER released until physical retirement is bracketed
///    between two matching terminal `Ctrl` snapshots and all 8 SM2 counters.
/// 2. Dropping an active gated flight ALWAYS attempts to drive `GATE_SOB` to
///    `GATE_CANCEL_TICKET (32767)` before draining, so no drop path waits on a
///    gate it never releases.
pub(super) struct FlightGuard<'a, B: OwnerBackend> {
    backend: &'a mut B,
    spec: FlightSpec,
    gate_value: u32,
    peer_receipt_range: Option<(u32, u32)>,
    done: bool,
}

impl<'a, B: OwnerBackend> FlightGuard<'a, B> {
    /// Arm the guard before the doorbell, including for unwinding after a posted write.
    fn publish(
        backend: &'a mut B,
        spec: FlightSpec,
        gate_value: u32,
        peer_receipt_range: Option<(u32, u32)>,
    ) -> Self {
        let role = spec.role;
        let seq = spec.seq;
        let guard = Self {
            backend,
            spec,
            gate_value,
            peer_receipt_range,
            done: false,
        };
        guard.backend.publish_seq(role, seq);
        guard
    }

    fn drain(
        &mut self,
        expected_repeats: Option<u32>,
        exact_gate: Option<u32>,
    ) -> Result<CompletedFlight> {
        let start = Instant::now();
        let wait_limit = self.backend.wait_limit();
        let mut late = false;
        #[cfg(test)]
        let mut unproven_polls = 0usize;
        let expect = CounterExpectation {
            gate_value: exact_gate,
            peer_receipt_range: self.peer_receipt_range,
        };
        loop {
            let a = self.backend.read_ctrl(self.spec.role);
            let counters = self.backend.all_counters();
            let b = self.backend.read_ctrl(self.spec.role);
            match classify_observation(&self.spec, &a, &b, counters, expected_repeats, expect) {
                Observation::CompletedExact {
                    repeats,
                    ops,
                    chunks,
                    counters,
                } => {
                    self.done = true;
                    fence(Ordering::SeqCst);
                    self.backend.set_last_ctrl(self.spec.role, b);
                    if late {
                        return Err(format!(
                            "PDMA {:?} submission completed late {b:x?}",
                            self.spec.role
                        )
                        .into());
                    }
                    return Ok(CompletedFlight {
                        ctrl: b,
                        repeats,
                        ops,
                        chunks,
                        counters,
                    });
                }
                Observation::CompletedUnexpected {
                    repeats,
                    ops,
                    chunks,
                    counters,
                } => {
                    // Retirement IS physically proven; buffers may unpin, but report mismatch.
                    self.done = true;
                    fence(Ordering::SeqCst);
                    self.backend.set_last_ctrl(self.spec.role, b);
                    return Err(format!(
                        "PDMA {:?} retired with unexpected prefix repeats={repeats} ops={ops} chunks={chunks} expected={expected_repeats:?} SM2={counters:?} expected_gate={exact_gate:?}",
                        self.spec.role
                    )
                    .into());
                }
                Observation::RefusedAtPrefix {
                    repeats,
                    fault,
                    detail,
                    aux,
                    counters,
                } => {
                    // Zero DMA in flight is physically proven; safe to unpin, report fault.
                    self.done = true;
                    fence(Ordering::SeqCst);
                    self.backend.set_last_ctrl(self.spec.role, b);
                    return Err(format!(
                        "PDMA {:?} refused/stopped at prefix repeats={repeats} fault={fault} detail={detail:#x} aux={aux:#x} SM2={counters:?}",
                        self.spec.role
                    )
                    .into());
                }
                Observation::Unproven => {}
            }
            if start.elapsed() >= wait_limit || late {
                let status = self.spec.flight.confirm(&a, &b);
                if !late {
                    let _ = writeln!(
                        std::io::stderr(),
                        "PDMA {:?} repeat retirement unproven. Keeping all buffers mapped. {status:x?} SM2 {counters:?} {b:x?}",
                        self.spec.role
                    );
                    late = true;
                }
                #[cfg(test)]
                if let Some(cap) = self.backend.max_unproven_polls() {
                    unproven_polls += 1;
                    if unproven_polls >= cap {
                        // Test-only escape hatch: intentionally leave `self.done == false`
                        // to prove buffers were NOT released! Caller in test must inspect
                        // `is_done()` / leak-safe behavior.
                        return Err(format!(
                            "PDMA {:?} unproven completion kept pinned ({status:x?} SM2 {counters:?})",
                            self.spec.role
                        )
                        .into());
                    }
                }
                self.backend.poll_yield(true);
            } else {
                self.backend.poll_yield(false);
            }
        }
    }

    /// Wait for iteration `step_k` (`completed_repeats = step_k + 1`) of a
    /// gated ring to physically settle before issuing the next ticket.
    fn wait_step(&mut self, step_k: u32) -> Result<()> {
        let start = Instant::now();
        let wait_limit = self.backend.wait_limit();
        #[cfg(test)]
        let mut polls = 0usize;
        loop {
            let a = self.backend.read_ctrl(self.spec.role);
            let counters = self.backend.all_counters();
            let b = self.backend.read_ctrl(self.spec.role);
            match classify_step(&self.spec, step_k, &a, counters, &b) {
                StepStatus::Settled => return Ok(()),
                StepStatus::Abort => {
                    return Err(format!(
                        "PDMA {:?} gated step {step_k} aborted early SM2={counters:?} {b:x?}",
                        self.spec.role
                    )
                    .into());
                }
                StepStatus::Waiting => {}
            }
            if start.elapsed() >= wait_limit {
                return Err(format!(
                    "PDMA {:?} gated step {step_k} timed out SM2={counters:?} {b:x?}",
                    self.spec.role
                )
                .into());
            }
            #[cfg(test)]
            if let Some(cap) = self.backend.max_unproven_polls() {
                polls += 1;
                if polls >= cap {
                    return Err(format!(
                        "PDMA {:?} gated step {step_k} stalled SM2={counters:?}",
                        self.spec.role
                    )
                    .into());
                }
            }
            self.backend.poll_yield(false);
        }
    }

    /// Advance `GATE_SOB` from `self.gate_value` to `next_gate` using the peer
    /// PDMA worker's dedicated scratch ring.
    fn advance_gate(
        &mut self,
        next_gate: u32,
        current_target_sob: u32,
        is_cancel: bool,
    ) -> Result<()> {
        let max_target_sob = if is_cancel {
            current_target_sob
        } else {
            self.spec.expected_sob_after(next_gate)?
        };
        drive_gate_sob(
            self.backend,
            peer_role(self.spec.role),
            self.gate_value,
            next_gate,
            current_target_sob,
            max_target_sob,
        )?;
        self.gate_value = next_gate;
        Ok(())
    }

    /// A peer may have posted its ticket before its page check failed.
    /// Recover from the physical ticket only while the target still owns
    /// this publication. A fault or impossible counter forbids new work.
    fn cancel_window(&self) -> Option<(u32, u32, u32)> {
        let a = self.backend.read_ctrl(self.spec.role);
        let seen = self.backend.all_counters();
        let b = self.backend.read_ctrl(self.spec.role);
        let ticket = seen[GATE_SLOT];
        if !stable(a, b)
            || !b.is_ready_for(self.spec.role)
            || self.spec.flight.confirm(&a, &b) != Retirement::InProgress
            || seen[..GATE_SLOT] != [0; GATE_SLOT]
            || ticket == 0
            || ticket >= self.spec.repeat
            || !(self.gate_value..=self.gate_value.saturating_add(1)).contains(&ticket)
        {
            return None;
        }
        let done_ops = b
            .completed_ops
            .checked_sub(self.spec.before.completed_ops)?;
        let done_chunks = b
            .issued_chunks
            .checked_sub(self.spec.before.issued_chunks)?;
        // Each ticket requires a proven prefix through the previous one.
        // A counter outside that interval invalidates the cancellation.
        let allowed = |per: u32| Some((ticket - 1).checked_mul(per)?..=ticket.checked_mul(per)?);
        if !allowed(self.spec.count)?.contains(&done_ops)
            || !allowed(self.spec.fragments)?.contains(&done_chunks)
        {
            return None;
        }
        // At most the currently granted iteration may still be writing.
        let min = self.spec.flight.expected_receipt(ticket - 1)?;
        let max = self.spec.flight.expected_receipt(ticket)?;
        let current = seen[RECEIPT_SLOT];
        (min..=max)
            .contains(&current)
            .then_some((ticket, current, max))
    }

    fn cancel_and_drain(&mut self) {
        if self.spec.gated && self.gate_value < p::GATE_CANCEL_TICKET {
            // Retry a torn sample once. If there is no admissible target,
            // let the worker finish or reach its own gate timeout.
            if let Some((gate, receipt, max)) =
                self.cancel_window().or_else(|| self.cancel_window())
            {
                let sent = drive_gate_sob(
                    self.backend,
                    peer_role(self.spec.role),
                    gate,
                    p::GATE_CANCEL_TICKET,
                    receipt,
                    max,
                )
                .is_ok();
                #[cfg(test)]
                self.backend.note_drop_cancel(self.spec.role, sent);
                if sent {
                    self.gate_value = p::GATE_CANCEL_TICKET;
                }
            }
        }
        // All exit paths require a bracketed receipt for a whole prefix,
        // even when the peer stopped before writing the cancellation.
        let _ = self.drain(None, None);
    }

    #[cfg(test)]
    pub(super) fn is_done(&self) -> bool {
        self.done
    }
}

impl<B: OwnerBackend> Drop for FlightGuard<'_, B> {
    fn drop(&mut self) {
        if !self.done {
            self.cancel_and_drain();
        }
    }
}

/// Drive `GATE_SOB` (`slot 6`) from `cur_gate` to `next_gate` via a checked
/// ungated 1-descriptor scratch ring on `driver_role`.
pub(super) fn drive_gate_sob<B: OwnerBackend>(
    backend: &mut B,
    driver_role: Role,
    cur_gate: u32,
    next_gate: u32,
    target_sob_before: u32,
    target_sob_max: u32,
) -> Result<CompletedFlight> {
    if target_sob_before > target_sob_max || target_sob_max > p::SOB_VAL_MAX {
        return Err("PDMA gate driver target receipt outside range".into());
    }
    let driver_before = backend.read_ctrl(driver_role);
    let seq = driver_before
        .ack
        .checked_add(1)
        .ok_or("PDMA gate driver generation exhausted")?;
    let ring = build_gate_driver_ring(
        driver_role,
        seq,
        backend.hbm_dev_addr(),
        backend.gate_host_dev_addr(),
        cur_gate,
        next_gate,
    )?;
    let mut expected_idle = [0u32; 8];
    expected_idle[GATE_SLOT] = cur_gate;
    expected_idle[RECEIPT_SLOT] = target_sob_before;
    let peer_range = Some((target_sob_before, target_sob_max));
    // Before the WRCOMP write no new work is possible. Only recovery
    // from an interrupted publication can race a previously issued step.
    let recovering = next_gate == p::GATE_CANCEL_TICKET && target_sob_max > target_sob_before;
    let spec = stage_ring_pre_publish(
        backend,
        driver_role,
        &ring,
        GATE_SLOT,
        expected_idle,
        if recovering { peer_range } else { None },
    )?;
    let mut guard = FlightGuard::publish(backend, spec, cur_gate, peer_range);
    let settled = guard.drain(Some(1), None)?;
    drop(guard);
    backend.verify_ring_page(driver_role, &ring)?;
    Ok(settled)
}

/// Execute one checked Mode 1 data ring (ungated, pre-set gated, ordered
/// multi-ticket gated, or early-cancelled), optionally retaining `RECEIPT_SOB`
/// for a chained non-zero `initial` submission.
///
/// Pre-publication failures never arm `FlightGuard` and immediately restore any
/// pre-set gate counter to 0 while the target worker is provably idle.
pub(super) fn execute_ring<B: OwnerBackend>(
    backend: &mut B,
    role: Role,
    ring: &Ring,
    plan: GatePlan,
    clear_receipt_after: bool,
) -> Result<CompletedFlight> {
    // 1. Validate plan vs ring parameters BEFORE touching hardware or pre-setting gate.
    match plan {
        GatePlan::None => {
            if ring.gate != 0 {
                return Err("ungated plan given gated ring".into());
            }
        }
        GatePlan::PreSetSingle => {
            if ring.gate != GATE_SOB + 1 || ring.repeat != 1 {
                return Err("PreSetSingle requires gated repeat=1 ring".into());
            }
        }
        GatePlan::PreSetCancel => {
            if ring.gate != GATE_SOB + 1 || ring.repeat == 0 {
                return Err("PreSetCancel requires gated ring".into());
            }
        }
        GatePlan::OrderedAll => {
            if ring.gate != GATE_SOB + 1 || ring.repeat < 2 {
                return Err("OrderedAll requires gated repeat>=2 ring".into());
            }
        }
        GatePlan::OrderedCancelAfter(prefix) => {
            if ring.gate != GATE_SOB + 1 || prefix == 0 || prefix >= ring.repeat {
                return Err("OrderedCancelAfter requires 0 < prefix < repeat".into());
            }
        }
    }
    let before = backend.read_ctrl(role);
    let expected_seq = before
        .ack
        .checked_add(1)
        .ok_or("PDMA generation exhausted")?;
    ring.validate(role, expected_seq)
        .map_err(|e| format!("PDMA repeat ring preflight {e:?}"))?;

    // Reject a valid wire ring carrying another owner's windows, SOB
    // or watchdog before even the peer can publish a gate ticket.
    let owned = |base| p::PdmaWindow {
        base,
        bytes: DATA_BYTES,
        alignment: 128,
    };
    if ring.hbm != owned(backend.hbm_dev_addr())
        || ring.host != owned(backend.host_dev_addr())
        || !ring.sram.is_empty()
        || ring.watchdog_cg != 0
        || ring.entry[0].sob != RECEIPT_SOB
        // Keep both workers within the common subset of the two packet
        // definitions, even when reproducing a historical qualification.
        || ring.entry[..ring.count as usize].iter().any(|d| d.context_id() != 0)
        || !stable(before, backend.last_ctrl(role))
    {
        return Err("PDMA data ring is outside the verified owner".into());
    }

    // Verify idle counters before pre-setting any gate.
    let mut base_idle = [0u32; 8];
    base_idle[RECEIPT_SLOT] = ring.initial;
    let initial_seen = backend.all_counters();
    if initial_seen != base_idle {
        return Err(format!(
            "PDMA {role:?} non-idle SM2 counters before launch: {initial_seen:?}, expected {base_idle:?}"
        )
        .into());
    }

    // 2. If gated, pre-set GATE_SOB while target worker is provably idle.
    let pre_gate = match plan {
        GatePlan::None => 0,
        GatePlan::PreSetSingle | GatePlan::OrderedAll | GatePlan::OrderedCancelAfter(_) => 1,
        GatePlan::PreSetCancel => p::GATE_CANCEL_TICKET,
    };
    if pre_gate != 0 {
        drive_gate_sob(
            backend,
            peer_role(role),
            0,
            pre_gate,
            ring.initial,
            ring.initial,
        )?;
    }

    // 3. Stage command page + MODE..default_chunk BEFORE publishing SEQ.
    // On any pre-publication failure, clear pre-set GATE_SOB back to 0 cleanly
    // (target worker never saw SEQ, so zero live hang!).
    let mut launch_idle = base_idle;
    launch_idle[GATE_SLOT] = pre_gate;
    let spec = match stage_ring_pre_publish(backend, role, ring, RECEIPT_SLOT, launch_idle, None) {
        Ok(v) => v,
        Err(err) => {
            if pre_gate != 0 {
                if backend.all_counters() != launch_idle {
                    return Err(format!("{err}. PDMA counters changed before gate cleanup").into());
                }
                if let Err(cleanup) = backend.clear_bank1(pre_gate, 0) {
                    return Err(format!("{err}. PDMA gate cleanup failed: {cleanup}").into());
                }
                if backend.all_counters() != base_idle {
                    return Err(format!("{err}. PDMA gate cleanup did not settle").into());
                }
            }
            return Err(err);
        }
    };

    // 4. Arm the guard, then publish SEQ.
    let mut guard = FlightGuard::publish(backend, spec, pre_gate, None);

    // 5. Drive any ordered subsequent gate tickets after verifying each step's
    // exact physical RECEIPT_SOB + Ctrl progress.
    let (expected_repeats, expected_gate) = match plan {
        GatePlan::None => (ring.repeat, 0),
        GatePlan::PreSetSingle => (1, 1),
        GatePlan::PreSetCancel => (0, p::GATE_CANCEL_TICKET),
        GatePlan::OrderedAll => {
            for k in 0..(ring.repeat - 1) {
                guard.wait_step(k)?;
                let cur_sob = guard.spec.expected_sob_after(k + 1)?;
                guard.advance_gate(k + 2, cur_sob, false)?;
            }
            (ring.repeat, ring.repeat)
        }
        GatePlan::OrderedCancelAfter(prefix) => {
            for k in 0..prefix {
                guard.wait_step(k)?;
                let cur_sob = guard.spec.expected_sob_after(k + 1)?;
                if k + 1 < prefix {
                    guard.advance_gate(k + 2, cur_sob, false)?;
                } else {
                    guard.advance_gate(p::GATE_CANCEL_TICKET, cur_sob, true)?;
                }
            }
            (prefix, p::GATE_CANCEL_TICKET)
        }
    };

    // 6. Bracketed terminal retirement check (exact repeats, exact ops/chunks,
    // exact all 8 SM2 counters between two identical acknowledged Ctrl reads).
    let settled = guard.drain(Some(expected_repeats), Some(expected_gate))?;
    drop(guard);

    // 7. Post-retirement ring page readback + counter stability + cleanup.
    backend.verify_ring_page(role, ring)?;
    if backend.all_counters() != settled.counters {
        return Err(format!("PDMA {role:?} private counters drifted after retirement").into());
    }
    let clear_gate = settled.counters[GATE_SLOT];
    let clear_receipt = if clear_receipt_after {
        settled.counters[RECEIPT_SLOT]
    } else {
        0
    };
    if clear_gate != 0 || clear_receipt != 0 {
        backend.clear_bank1(clear_gate, clear_receipt)?;
    }
    let mut expected_post = [0u32; 8];
    if !clear_receipt_after {
        expected_post[RECEIPT_SLOT] = settled.counters[RECEIPT_SLOT];
    }
    if backend.all_counters() != expected_post {
        return Err(format!(
            "PDMA {role:?} post-clear SM2 counters {:?}, expected {expected_post:?}",
            backend.all_counters()
        )
        .into());
    }
    Ok(settled)
}

/// Test-only helper to construct a `FlightGuard` directly for negative drop and
/// unproven-completion tests without bypassing any production invariant.
#[cfg(test)]
pub(super) fn publish_for_test<'a, B: OwnerBackend>(
    backend: &'a mut B,
    role: Role,
    ring: &Ring,
    pre_gate: u32,
) -> Result<FlightGuard<'a, B>> {
    let mut idle = [0u32; 8];
    idle[GATE_SLOT] = pre_gate;
    idle[RECEIPT_SLOT] = ring.initial;
    let spec = stage_ring_pre_publish(backend, role, ring, RECEIPT_SLOT, idle, None)?;
    Ok(FlightGuard::publish(backend, spec, pre_gate, None))
}

#[cfg(test)]
pub(super) fn drain_guard_for_test<B: OwnerBackend>(
    guard: &mut FlightGuard<'_, B>,
    expected_repeats: Option<u32>,
    exact_gate: Option<u32>,
) -> Result<CompletedFlight> {
    guard.drain(expected_repeats, exact_gate)
}
