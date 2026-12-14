// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic offline firmware emulator, end-to-end `--repeat-sweep`
//! verification, negative controls and cancellation during unwinding.

use super::{
    DATA_BYTES, GATE_SLOT, GATE_SOB, HBM_TOTAL_BYTES, HostSpan, LayoutCheck, PAGE, RECEIPT_SLOT,
    RECEIPT_SOB, Role,
    cases::{apply_ring_model, fill_pattern, run_repeat_sweep},
    flight::{
        CounterExpectation, FlightSpec, GatePlan, Observation, OwnerBackend,
        build_gate_driver_ring, classify_observation, classify_step, drain_guard_for_test,
        execute_ring, publish_for_test,
    },
    p, validate_layout,
};
use crate::pdma::{ControlPublication, Retirement, RingBuilder};
use g2cf_proto::pdma::{Ctrl, Desc, Direction, Ring};
use std::time::Duration;

const SIM_HOST_BASE: u64 = p::HOST_VA_BASE + 0x0010_0000;
const SIM_GATE_HOST_BASE: u64 = p::HOST_VA_BASE + 0x0002_0000;
const SIM_TX_PAGE_CORE: u32 = 0x9000_1000;
const SIM_RX_PAGE_CORE: u32 = 0x9000_2000;
const SIM_HBM_BASE: u64 = p::HBM_USER_BASE + 0x0010_0000;

#[derive(Clone, Debug)]
struct ActiveSimRing {
    ring: Ring,
    k: u32,
    target_sob: u32,
    gate_spins: u32,
}

#[derive(Clone, Debug)]
struct SimWorker {
    ctrl: Ctrl,
    last: Ctrl,
    page: [u32; PAGE as usize / 4],
    active: Option<ActiveSimRing>,
    seq_publishes: u32,
    rings_seen: Vec<Ring>,
}

impl SimWorker {
    fn new(role: Role) -> Self {
        let ctrl = Ctrl {
            magic: p::MAGIC,
            abi: p::ABI,
            caps: role.caps(),
            state: p::STATE_READY,
            fault: p::FAULT_NONE,
            arc: role.arc_id(),
            role: role as u32,
            heartbeat: 1,
            queue_count: role.max_queues(),
            ..Ctrl::default()
        };
        Self {
            ctrl,
            last: ctrl,
            page: [0; PAGE as usize / 4],
            active: None,
            seq_publishes: 0,
            rings_seen: Vec::new(),
        }
    }

    fn fail_closed(&mut self, code: u32, stage: u32, idx: u32, aux: u32) {
        self.ctrl.fault_detail = (stage << 24) | ((idx & 0xff) << 16) | (code & 0xffff);
        self.ctrl.fault_aux = aux;
        self.ctrl.fault = code;
        self.ctrl.state = p::STATE_FAULT;
        self.active = None;
    }
}

/// Clean-room software emulator of `upstream main.c:run_ring` and
/// `validate.h` for both `PDMA_0` (RX) and `PDMA_1` (TX) plus 8 SM2 counters.
struct SimBackend {
    tx: SimWorker,
    rx: SimWorker,
    counters: [u32; 8],
    host: Vec<u8>,
    hbm: Vec<u8>,
    gate_scratch_host: [u32; PAGE as usize / 4],
    gate_scratch_hbm: Vec<u8>,
    /// Bounded spin threshold in the emulator to test `PDMA_FAULT_GATE_TIMEOUT`.
    gate_timeout_spins: u32,
    /// Optional fault injection hooks for negative controls.
    corrupt_ring_page_after_write: Option<Role>,
    corrupt_mode_write: Option<Role>,
    inject_sob_overshoot: Option<Role>,
    posted_counts: Option<(u32, u32)>,
    fail_page_after_publish: Option<(Role, u32)>,
    unwind_after_publish: Option<Role>,
    drop_cancel_events: Vec<(Role, bool)>,
    unproven_cap: Option<usize>,
}

impl SimBackend {
    fn new() -> Self {
        Self {
            tx: SimWorker::new(Role::Tx),
            rx: SimWorker::new(Role::Rx),
            counters: [0; 8],
            host: vec![0; DATA_BYTES as usize],
            hbm: vec![0; DATA_BYTES as usize],
            gate_scratch_host: [0; PAGE as usize / 4],
            gate_scratch_hbm: vec![0; (2 * PAGE) as usize],
            gate_timeout_spins: 16,
            corrupt_ring_page_after_write: None,
            corrupt_mode_write: None,
            inject_sob_overshoot: None,
            posted_counts: None,
            fail_page_after_publish: None,
            unwind_after_publish: None,
            drop_cancel_events: Vec::new(),
            unproven_cap: None,
        }
    }

    fn worker(&self, role: Role) -> &SimWorker {
        match role {
            Role::Tx => &self.tx,
            Role::Rx => &self.rx,
        }
    }

    fn worker_mut(&mut self, role: Role) -> &mut SimWorker {
        match role {
            Role::Tx => &mut self.tx,
            Role::Rx => &mut self.rx,
        }
    }

    fn sob_slot(sob_id: u32) -> Option<usize> {
        let base = super::sync::SM * 8192 + super::sync::SOB;
        let off = sob_id.checked_sub(base)?;
        (off < 8).then_some(off as usize)
    }

    fn start_ring(&mut self, role: Role) {
        let seq = self.worker(role).ctrl.seq;
        let mode = self.worker(role).ctrl.mode;
        let raddr = self.worker(role).ctrl.ring_addr;
        let rbytes = self.worker(role).ctrl.ring_bytes;
        let done_seq = self.worker(role).ctrl.ack;
        if self.worker(role).ctrl.fault != 0 {
            return;
        }
        if mode != p::MODE_RING
            || !p::ring_core_addr_valid(raddr)
            || rbytes != p::RING_BYTES as u32
            || seq == 0
            || seq != done_seq + 1
        {
            self.worker_mut(role)
                .fail_closed(p::FAULT_BAD_CTRL, p::STAGE_CTRL, 0, raddr);
            return;
        }
        let mut ring_words = [0u32; p::RING_WORDS];
        ring_words.copy_from_slice(&self.worker(role).page[..p::RING_WORDS]);
        let ring = Ring::from_words(&ring_words);
        assert_eq!(ring.to_words(), ring_words, "ring round-trip mismatch");
        self.worker_mut(role).rings_seen.push(ring);
        if let Err(err) = ring.validate(role, seq) {
            self.worker_mut(role).fail_closed(
                err.fault_code(),
                p::STAGE_RING_PREFLIGHT,
                0,
                ring.magic,
            );
            return;
        }
        let comp_sob = ring.entry[0].sob;
        let Some(comp_slot) = Self::sob_slot(comp_sob) else {
            self.worker_mut(role).fail_closed(
                p::FAULT_BAD_RING,
                p::STAGE_RING_PREFLIGHT,
                0,
                comp_sob,
            );
            return;
        };
        let observed = self.counters[comp_slot];
        if observed != ring.initial {
            self.worker_mut(role).fail_closed(
                p::FAULT_BAD_SOB_INIT,
                p::STAGE_RING_EXEC,
                0,
                observed,
            );
            return;
        }
        let w = self.worker_mut(role);
        w.ctrl.last_sob = comp_sob;
        w.active = Some(ActiveSimRing {
            ring,
            k: 0,
            target_sob: ring.initial,
            gate_spins: 0,
        });
    }

    /// Advance one worker by at most one repeat iteration (faithful to
    /// `upstream main.c:439-526`).
    fn step_worker(&mut self, role: Role) {
        self.worker_mut(role).ctrl.heartbeat = self.worker(role).ctrl.heartbeat.wrapping_add(1);
        let Some(mut act) = self.worker_mut(role).active.take() else {
            return;
        };
        let seq = self.worker(role).ctrl.seq;
        if act.k >= act.ring.repeat {
            let w = self.worker_mut(role);
            w.ctrl.ack = seq;
            return;
        }
        if act.ring.gate != 0 {
            let gate_sob = act.ring.gate - 1;
            let Some(gslot) = Self::sob_slot(gate_sob) else {
                self.worker_mut(role)
                    .fail_closed(p::FAULT_BAD_GATE, p::STAGE_RING_EXEC, act.k, 0);
                return;
            };
            let ticket = self.counters[gslot];
            if ticket == act.k {
                act.gate_spins += 1;
                if act.gate_spins >= self.gate_timeout_spins {
                    self.worker_mut(role).fail_closed(
                        p::FAULT_GATE_TIMEOUT,
                        p::STAGE_RING_EXEC,
                        act.k,
                        seq,
                    );
                } else {
                    self.worker_mut(role).active = Some(act);
                }
                return;
            }
            if ticket == p::GATE_CANCEL_TICKET {
                let w = self.worker_mut(role);
                w.ctrl.ack = seq;
                return;
            }
            if ticket != act.k + 1 {
                self.worker_mut(role).fail_closed(
                    p::FAULT_BAD_GATE,
                    p::STAGE_RING_EXEC,
                    act.k,
                    ticket,
                );
                return;
            }
        }

        // Execute all descriptors of iteration `act.k`.
        let comp_slot = Self::sob_slot(act.ring.entry[0].sob).unwrap();
        let ring_chunk = act.ring.chunk_bytes;
        for i in 0..act.ring.count as usize {
            let d = act.ring.entry[i];
            let dir = d.direction().unwrap();
            let qchunk = if d.no_frag() { 0 } else { ring_chunk };
            let chunks = if qchunk == 0 {
                1
            } else {
                d.bytes.div_ceil(qchunk)
            };
            let src = d
                .src
                .wrapping_add(u64::from(act.k) * u64::from(act.ring.src_stride));
            let dst = d
                .dst
                .wrapping_add(u64::from(act.k) * u64::from(act.ring.dst_stride));
            let len = d.bytes as usize;

            // Execute data move in either main DATA_BYTES buffers or scratch buffers.
            if d.is_memset() {
                let fill = d.src.to_le_bytes();
                if dst >= SIM_HBM_BASE + u64::from(DATA_BYTES) {
                    let off = (dst - (SIM_HBM_BASE + u64::from(DATA_BYTES))) as usize;
                    for (j, byte) in self.gate_scratch_hbm[off..off + len].iter_mut().enumerate() {
                        *byte = fill[j & 7];
                    }
                } else {
                    let off = (dst - SIM_HBM_BASE) as usize;
                    for (j, byte) in self.hbm[off..off + len].iter_mut().enumerate() {
                        *byte = fill[j & 7];
                    }
                }
            } else {
                match dir {
                    Direction::Host2Dev => {
                        if src >= SIM_GATE_HOST_BASE && src < SIM_GATE_HOST_BASE + u64::from(PAGE) {
                            let soff = (src - SIM_GATE_HOST_BASE) as usize;
                            let doff = (dst - (SIM_HBM_BASE + u64::from(DATA_BYTES))) as usize;
                            let src_bytes: Vec<u8> = self
                                .gate_scratch_host
                                .iter()
                                .flat_map(|w| w.to_le_bytes())
                                .collect();
                            self.gate_scratch_hbm[doff..doff + len]
                                .copy_from_slice(&src_bytes[soff..soff + len]);
                        } else {
                            let s = (src - SIM_HOST_BASE) as usize;
                            let t = (dst - SIM_HBM_BASE) as usize;
                            self.hbm[t..t + len].copy_from_slice(&self.host[s..s + len]);
                        }
                    }
                    Direction::Dev2Host => {
                        let s = (src - SIM_HBM_BASE) as usize;
                        let t = (dst - SIM_HOST_BASE) as usize;
                        self.host[t..t + len].copy_from_slice(&self.hbm[s..s + len]);
                    }
                    Direction::Dev2Dev => {
                        let s = (src - SIM_HBM_BASE) as usize;
                        let t = (dst - SIM_HBM_BASE) as usize;
                        self.hbm.copy_within(s..s + len, t);
                    }
                }
            }

            self.worker_mut(role).ctrl.issued_chunks += chunks;
            act.target_sob += d.delta;
            self.counters[comp_slot] += d.delta;
            if self.inject_sob_overshoot == Some(role) {
                self.counters[comp_slot] += 1;
            }
            let obs = self.counters[comp_slot];
            if obs != act.target_sob {
                self.worker_mut(role).fail_closed(
                    p::FAULT_SOB_OVERSHOOT,
                    p::STAGE_RING_EXEC,
                    i as u32,
                    obs,
                );
                return;
            }
            let w = self.worker_mut(role);
            w.ctrl.completed_ops += 1;
            w.ctrl.last_bytes = d.bytes;
            w.ctrl.last_source =
                ((i as u32) << 16) | ((dir as u32) << 8) | if d.is_memset() { 2 } else { 1 };
        }

        act.k += 1;
        act.gate_spins = 0;
        if act.k >= act.ring.repeat {
            self.worker_mut(role).ctrl.ack = seq;
        } else {
            self.worker_mut(role).active = Some(act);
        }
    }

    fn tick(&mut self) {
        self.step_worker(Role::Tx);
        self.step_worker(Role::Rx);
    }
}

impl OwnerBackend for SimBackend {
    fn host_dev_addr(&self) -> u64 {
        SIM_HOST_BASE
    }

    fn hbm_dev_addr(&self) -> u64 {
        SIM_HBM_BASE
    }

    fn gate_host_dev_addr(&self) -> u64 {
        SIM_GATE_HOST_BASE
    }

    fn page_core_addr(&self, role: Role) -> u32 {
        match role {
            Role::Tx => SIM_TX_PAGE_CORE,
            Role::Rx => SIM_RX_PAGE_CORE,
        }
    }

    fn last_ctrl(&self, role: Role) -> Ctrl {
        self.worker(role).last
    }

    fn set_last_ctrl(&mut self, role: Role, ctrl: Ctrl) {
        self.worker_mut(role).last = ctrl;
    }

    fn read_ctrl(&self, role: Role) -> Ctrl {
        self.worker(role).ctrl
    }

    fn write_mode_words(&mut self, role: Role, words: [u32; 4]) {
        let corrupt = self.corrupt_mode_write == Some(role);
        let w = self.worker_mut(role);
        w.ctrl.mode = words[0];
        w.ctrl.ring_addr = words[1];
        w.ctrl.ring_bytes = words[2];
        w.ctrl.default_chunk = words[3];
        if corrupt {
            w.ctrl.ring_bytes ^= 4;
        }
    }

    fn publish_seq(&mut self, role: Role, seq: u32) {
        let w = self.worker_mut(role);
        w.seq_publishes += 1;
        w.ctrl.seq = seq;
        self.start_ring(role);
        // Step once immediately so ungated/pre-set gates make prompt progress.
        self.step_worker(role);
        if let Some((ops, chunks)) = self.posted_counts.take() {
            let ctrl = &mut self.worker_mut(role).ctrl;
            ctrl.completed_ops = ops;
            ctrl.issued_chunks = chunks;
        }
        if self.unwind_after_publish == Some(role) {
            self.unwind_after_publish = None;
            panic!("simulated unwind at posted doorbell");
        }
    }

    fn write_and_verify_ring_page(&mut self, role: Role, ring: &Ring) -> super::Result<()> {
        let mut page = [0u32; PAGE as usize / 4];
        page[..p::RING_WORDS].copy_from_slice(&ring.to_words());
        self.worker_mut(role).page = page;
        if self.corrupt_ring_page_after_write == Some(role) {
            self.worker_mut(role).page[p::RING_WORDS] = 0xdead_beef;
        }
        self.verify_ring_page(role, ring)
    }

    fn verify_ring_page(&self, role: Role, ring: &Ring) -> super::Result<()> {
        let mut expected = [0u32; PAGE as usize / 4];
        expected[..p::RING_WORDS].copy_from_slice(&ring.to_words());
        if self.worker(role).page != expected
            || (self.fail_page_after_publish == Some((role, ring.seq))
                && self.worker(role).ctrl.ack == ring.seq)
        {
            return Err(format!("PDMA {role:?} simulated command page mismatch").into());
        }
        Ok(())
    }

    fn all_counters(&self) -> [u32; 8] {
        self.counters
    }

    fn clear_bank1(&mut self, gate_val: u32, receipt_val: u32) -> super::Result<()> {
        if gate_val != 0 {
            self.counters[GATE_SLOT] = 0;
        }
        if receipt_val != 0 {
            self.counters[RECEIPT_SLOT] = 0;
        }
        Ok(())
    }

    fn put_host(&mut self, data: &[u8]) -> super::Result<()> {
        if data.len() != DATA_BYTES as usize {
            return Err("bad host len".into());
        }
        self.host.copy_from_slice(data);
        Ok(())
    }

    fn verify_host(&self, expected: &[u8]) -> super::Result<()> {
        if self.host != expected {
            let pos = self
                .host
                .iter()
                .zip(expected)
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            return Err(format!(
                "sim host mismatch at byte {pos}: got {:#x}, expected {:#x}",
                self.host[pos], expected[pos]
            )
            .into());
        }
        Ok(())
    }

    fn init_gate_scratch(&mut self) -> super::Result<()> {
        for (i, w) in self.gate_scratch_host.iter_mut().enumerate() {
            *w = 0x5a5a_5a5a ^ (i as u32);
        }
        Ok(())
    }

    fn poll_yield(&mut self, _late: bool) {
        self.tick();
    }

    fn wait_limit(&self) -> Duration {
        Duration::from_millis(50)
    }

    fn max_unproven_polls(&self) -> Option<usize> {
        self.unproven_cap
    }

    fn note_drop_cancel(&mut self, role: Role, succeeded: bool) {
        self.drop_cancel_events.push((role, succeeded));
    }
}

#[test]
fn full_repeat_sweep_passes_on_clean_room_firmware_emulator() {
    let mut sim = SimBackend::new();
    run_repeat_sweep(&mut sim).unwrap();
    assert_eq!(sim.counters, [0; 8]);
    assert!(sim.tx.ctrl.is_ready_for(Role::Tx));
    assert!(sim.rx.ctrl.is_ready_for(Role::Rx));
    assert_eq!(sim.tx.ctrl.seq, sim.tx.ctrl.ack);
    assert_eq!(sim.rx.ctrl.seq, sim.rx.ctrl.ack);
    assert_eq!(
        (
            sim.tx.rings_seen.len(),
            sim.tx.ctrl.completed_ops,
            sim.tx.ctrl.issued_chunks
        ),
        (55, 74, 85)
    );
    assert_eq!(
        (
            sim.rx.rings_seen.len(),
            sim.rx.ctrl.completed_ops,
            sim.rx.ctrl.issued_chunks
        ),
        (81, 119, 148)
    );
    // Every emitted ring must independently pass g2cf_proto validation and round-trip.
    for (role, rings) in [
        (Role::Tx, &sim.tx.rings_seen),
        (Role::Rx, &sim.rx.rings_seen),
    ] {
        for (idx, ring) in rings.iter().enumerate() {
            let seq = (idx + 1) as u32;
            ring.validate(role, seq).unwrap();
            assert_eq!(Ring::from_words(&ring.to_words()), *ring);
            assert_eq!(ring.watchdog_cg, 0);
        }
    }
}

#[test]
fn layout_validation_rejects_every_bad_extent_overlap_and_pointer() {
    let gate_lo = p::sob_id_to_lbw_lo(GATE_SOB).unwrap();
    let receipt_lo = p::sob_id_to_lbw_lo(RECEIPT_SOB).unwrap();
    let good = LayoutCheck {
        host_pool_dev: p::HOST_VA_BASE,
        host_pool_core: 0x9000_0000,
        host_pool_host: 0x7000_0000_0000,
        host_pool_size: 0x0100_0000,
        hbm_pool_dev: p::HBM_USER_BASE + 0x0100_0000,
        hbm_pool_size: 0x0200_0000,
        tx_page: HostSpan {
            dev_addr: p::HOST_VA_BASE + 0x1000,
            core_addr: 0x9000_1000,
            host_addr: 0x7000_0000_1000,
            bytes: PAGE.into(),
        },
        rx_page: HostSpan {
            dev_addr: p::HOST_VA_BASE + 0x2000,
            core_addr: 0x9000_2000,
            host_addr: 0x7000_0000_2000,
            bytes: PAGE.into(),
        },
        gate_host: HostSpan {
            dev_addr: p::HOST_VA_BASE + 0x3000,
            core_addr: 0x9000_3000,
            host_addr: 0x7000_0000_3000,
            bytes: PAGE.into(),
        },
        bounce: HostSpan {
            dev_addr: p::HOST_VA_BASE + 0x10_0000,
            core_addr: 0x9010_0000,
            host_addr: 0x7000_0010_0000,
            bytes: DATA_BYTES.into(),
        },
        hbm_dev: p::HBM_USER_BASE + 0x0110_0000,
        hbm_bytes: HBM_TOTAL_BYTES.into(),
        gate_sob_addr: (u64::from(p::G2_LBW_HI32) << 32) | u64::from(gate_lo),
        receipt_sob_addr: (u64::from(p::G2_LBW_HI32) << 32) | u64::from(receipt_lo),
        initial_counters: [0; 8],
    };
    let protected = [
        (p::HBM_USER_BASE, 0x0080_0000),
        (p::HBM_USER_BASE + 0x0080_0000, 0x0080_0000),
    ];
    validate_layout(&good, &protected).unwrap();

    // Negative controls covering every single guard.
    let bad_cases: Vec<LayoutCheck> = vec![
        LayoutCheck {
            tx_page: HostSpan {
                host_addr: 0,
                ..good.tx_page
            },
            ..good
        },
        LayoutCheck {
            bounce: HostSpan {
                host_addr: 0,
                ..good.bounce
            },
            ..good
        },
        LayoutCheck {
            tx_page: HostSpan {
                core_addr: 0x5000_1000, // wrong region (5 instead of 9)
                ..good.tx_page
            },
            ..good
        },
        LayoutCheck {
            rx_page: HostSpan {
                core_addr: good.rx_page.core_addr + 4, // unaligned core_addr
                ..good.rx_page
            },
            ..good
        },
        LayoutCheck {
            rx_page: good.tx_page, // overlapping command pages
            ..good
        },
        LayoutCheck {
            gate_host: HostSpan {
                dev_addr: good.bounce.dev_addr,
                host_addr: good.bounce.host_addr,
                ..good.gate_host
            },
            ..good
        },
        LayoutCheck {
            host_pool_dev: p::HOST_MSIX_HOLE_BASE - 0x20_0000,
            tx_page: HostSpan {
                dev_addr: p::HOST_MSIX_HOLE_BASE - 0x1000,
                core_addr: 0x901f_f000,
                host_addr: 0x7000_001f_f000,
                bytes: PAGE.into(),
            },
            bounce: HostSpan {
                dev_addr: p::HOST_MSIX_HOLE_BASE - 0x1000, // crosses MSI-X hole
                core_addr: 0x901f_f000,
                host_addr: 0x7000_001f_f000,
                bytes: DATA_BYTES.into(),
            },
            ..good
        },
        LayoutCheck {
            hbm_bytes: u64::from(HBM_TOTAL_BYTES) - u64::from(PAGE),
            ..good
        },
        LayoutCheck {
            hbm_dev: good.hbm_pool_dev + good.hbm_pool_size - u64::from(PAGE), // exceeds HBM pool
            ..good
        },
        LayoutCheck {
            gate_sob_addr: good.receipt_sob_addr, // gate == receipt
            ..good
        },
        LayoutCheck {
            receipt_sob_addr: good.receipt_sob_addr + 4,
            ..good
        },
    ];
    for (idx, bad) in bad_cases.iter().enumerate() {
        assert!(
            validate_layout(bad, &protected).is_err(),
            "layout negative control {idx} should fail"
        );
    }
    // Protected pool overlap.
    assert!(validate_layout(&good, &[(good.hbm_dev, u64::from(PAGE))]).is_err());
    // Any non-zero initial counter in slots 0..8.
    for slot in 0..8 {
        let mut bad = good;
        bad.initial_counters[slot] = 1;
        assert!(validate_layout(&bad, &protected).is_err());
    }
}

#[test]
fn pre_publication_failures_never_publish_seq_or_hang_and_clear_preset_gate() {
    let make_valid_tx = |seq: u32, gated: bool| {
        let mut b = RingBuilder::new(Role::Tx, seq)
            .hbm_window(SIM_HBM_BASE, DATA_BYTES, 128)
            .host_window(SIM_HOST_BASE, DATA_BYTES, 128)
            .repeat(4)
            .chunk_bytes(PAGE)
            .strides(2 * PAGE, 2 * PAGE);
        if gated {
            b = b.gate_sob(GATE_SOB);
        }
        b.push(Desc {
            src: SIM_HOST_BASE + u64::from(PAGE),
            dst: SIM_HBM_BASE + u64::from(PAGE),
            bytes: PAGE,
            flags: Desc::make_flags(Direction::Host2Dev, false, false, 0),
            sob: RECEIPT_SOB,
            delta: 1,
        })
        .unwrap()
        .build()
        .unwrap()
    };

    // Valid wire encodings can still describe someone else's resources.
    let base = make_valid_tx(1, true);
    let mut wrong_slot = base;
    wrong_slot.entry[0].sob -= 2;
    // Keep live qualification compatible with the zero-tag subset of
    // older direct workers. Even a later entry must fail before a ticket.
    let mut tagged = base;
    tagged.count = 2;
    tagged.src_stride = 0;
    tagged.dst_stride = 0;
    tagged.entry[1] = tagged.entry[0];
    tagged.entry[1].flags |= 2 << p::DESC_CTX_SHIFT;
    for wrong in [
        tagged,
        wrong_slot,
        Ring {
            watchdog_cg: 1,
            ..base
        },
        Ring {
            host: p::PdmaWindow {
                bytes: DATA_BYTES + PAGE,
                ..base.host
            },
            ..base
        },
        Ring {
            hbm: p::PdmaWindow {
                bytes: DATA_BYTES + PAGE,
                ..base.hbm
            },
            ..base
        },
    ] {
        wrong.validate(Role::Tx, 1).unwrap();
        let mut sim = SimBackend::new();
        assert!(execute_ring(&mut sim, Role::Tx, &wrong, GatePlan::OrderedAll, true).is_err());
        assert_eq!((sim.tx.seq_publishes, sim.rx.seq_publishes), (0, 0));
        assert_eq!(sim.counters, [0; 8]);
    }

    // Corrupt ring page readback on gated submission: must not publish TX seq
    //    AND must clean up the pre-set GATE_SOB back to 0!
    let mut sim = SimBackend::new();
    sim.corrupt_ring_page_after_write = Some(Role::Tx);
    let ring = make_valid_tx(1, true);
    assert!(execute_ring(&mut sim, Role::Tx, &ring, GatePlan::OrderedAll, true).is_err());
    assert_eq!(sim.tx.seq_publishes, 0);
    assert_eq!(sim.counters, [0; 8]);

    // 2. Corrupt MODE staging write readback on gated submission: must NOT publish TX seq
    //    AND must clean up pre-set GATE_SOB back to 0!
    let mut sim = SimBackend::new();
    sim.corrupt_mode_write = Some(Role::Tx);
    assert!(execute_ring(&mut sim, Role::Tx, &ring, GatePlan::PreSetCancel, true).is_err());
    assert_eq!(sim.tx.seq_publishes, 0);
    assert_eq!(sim.counters, [0; 8]);

    // 3. Non-idle counter in another role's slot (0..=5): refused pre-publish.
    for slot in 0..6 {
        let mut sim = SimBackend::new();
        sim.counters[slot] = 1;
        let ring = make_valid_tx(1, false);
        assert!(execute_ring(&mut sim, Role::Tx, &ring, GatePlan::None, true).is_err());
        assert_eq!(sim.tx.seq_publishes, 0);
    }

    // 4. Invalid ABI combinations rejected by RingBuilder / validate before any publish:
    //    - stride < bytes
    //    - unaligned stride
    //    - count > 1 with stride
    //    - memset with src_stride != 0
    //    - overlapping strided D2D envelopes
    //    - gate == comp_sob
    let base_desc = Desc {
        src: SIM_HBM_BASE + u64::from(PAGE),
        dst: SIM_HBM_BASE + u64::from(8 * PAGE),
        bytes: PAGE,
        flags: Desc::make_flags(Direction::Dev2Dev, false, false, 0),
        sob: RECEIPT_SOB,
        delta: 1,
    };
    assert!(
        RingBuilder::new(Role::Rx, 1)
            .hbm_window(SIM_HBM_BASE, DATA_BYTES, 128)
            .repeat(4)
            .strides(PAGE - 128, PAGE) // stride < bytes
            .push(base_desc)
            .unwrap()
            .build()
            .is_err()
    );
    assert!(
        RingBuilder::new(Role::Rx, 1)
            .hbm_window(SIM_HBM_BASE, DATA_BYTES, 128)
            .repeat(4)
            .strides(PAGE + 64, PAGE) // not 128-byte aligned
            .push(base_desc)
            .unwrap()
            .build()
            .is_err()
    );
    assert!(
        RingBuilder::new(Role::Rx, 1)
            .hbm_window(SIM_HBM_BASE, DATA_BYTES, 128)
            .repeat(2)
            .strides(2 * PAGE, 2 * PAGE)
            .push(base_desc)
            .unwrap()
            .push(base_desc) // count == 2 with stride
            .unwrap()
            .build()
            .is_err()
    );
    assert!(
        RingBuilder::new(Role::Rx, 1)
            .hbm_window(SIM_HBM_BASE, DATA_BYTES, 128)
            .repeat(2)
            .strides(PAGE, PAGE) // memset + src_stride != 0
            .push(Desc {
                flags: Desc::make_flags(Direction::Dev2Dev, true, false, 0),
                ..base_desc
            })
            .unwrap()
            .build()
            .is_err()
    );
    assert!(
        RingBuilder::new(Role::Rx, 1)
            .hbm_window(SIM_HBM_BASE, DATA_BYTES, 128)
            .repeat(4)
            .strides(4 * PAGE, 4 * PAGE) // envelopes [1..14) and [8..21) overlap!
            .push(base_desc)
            .unwrap()
            .build()
            .is_err()
    );
    assert!(
        RingBuilder::new(Role::Rx, 1)
            .hbm_window(SIM_HBM_BASE, DATA_BYTES, 128)
            .repeat(2)
            .gate_sob(RECEIPT_SOB) // gate == comp_sob
            .push(base_desc)
            .unwrap()
            .build()
            .is_err()
    );
}

#[test]
fn unproven_completion_refuses_release_for_every_counter_bit_and_fault() {
    let before = SimWorker::new(Role::Tx).ctrl;
    let ring = RingBuilder::new(Role::Tx, 1)
        .hbm_window(SIM_HBM_BASE, DATA_BYTES, 128)
        .host_window(SIM_HOST_BASE, DATA_BYTES, 128)
        .repeat(4)
        .initial_sob(9)
        .gate_sob(GATE_SOB)
        .chunk_bytes(PAGE)
        .strides(2 * PAGE, 2 * PAGE)
        .push(Desc {
            src: SIM_HOST_BASE + u64::from(PAGE),
            dst: SIM_HBM_BASE + u64::from(PAGE),
            bytes: PAGE + 128,
            flags: Desc::make_flags(Direction::Host2Dev, false, false, 3),
            sob: RECEIPT_SOB,
            delta: 2,
        })
        .unwrap()
        .build()
        .unwrap();
    let cmd = ControlPublication::ring_submit(1, SIM_TX_PAGE_CORE, 0).unwrap();
    let spec = FlightSpec::from_ring(Role::Tx, before, &ring, RECEIPT_SLOT, cmd).unwrap();

    // Case A: Exact zero-work cancel at k=0 with initial=9 -> RECEIPT stays 9, GATE=32767.
    let cancel0_ctrl = Ctrl {
        seq: 1,
        ack: 1,
        mode: p::MODE_RING,
        ring_addr: SIM_TX_PAGE_CORE,
        ring_bytes: p::RING_BYTES as u32,
        last_sob: RECEIPT_SOB,
        ..before
    };
    let c0 = [0, 0, 0, 0, 0, 0, p::GATE_CANCEL_TICKET, 9];
    assert!(matches!(
        classify_observation(
            &spec,
            &cancel0_ctrl,
            &cancel0_ctrl,
            c0,
            Some(0),
            CounterExpectation {
                gate_value: Some(p::GATE_CANCEL_TICKET),
                peer_receipt_range: None,
            }
        ),
        Observation::CompletedExact {
            repeats: 0,
            ops: 0,
            chunks: 0,
            ..
        }
    ));

    // Case B: Exact prefix=2 completion -> ops=2, chunks=4, RECEIPT=9+4=13, GATE=32767.
    let prefix2_ctrl = Ctrl {
        completed_ops: 2,
        issued_chunks: 4,
        last_bytes: PAGE + 128,
        last_source: (1 << 8) | 1,
        ..cancel0_ctrl
    };
    let c2 = [0, 0, 0, 0, 0, 0, p::GATE_CANCEL_TICKET, 13];
    let expect2 = CounterExpectation {
        gate_value: Some(p::GATE_CANCEL_TICKET),
        peer_receipt_range: None,
    };
    assert!(matches!(
        classify_observation(&spec, &prefix2_ctrl, &prefix2_ctrl, c2, Some(2), expect2),
        Observation::CompletedExact {
            repeats: 2,
            ops: 2,
            chunks: 4,
            ..
        }
    ));
    // Every single bit flip in slots 0..6 or RECEIPT_SLOT MUST return Unproven!
    for slot in [0usize, 1, 2, 3, 4, 5, RECEIPT_SLOT] {
        for bit in 0..32 {
            let mut torn = c2;
            torn[slot] ^= 1 << bit;
            assert_eq!(
                classify_observation(&spec, &prefix2_ctrl, &prefix2_ctrl, torn, Some(2), expect2),
                Observation::Unproven,
                "bit {bit} in slot {slot} must be Unproven"
            );
        }
    }
    // Torn Ctrl between a and b -> UnsafeKeepPinned -> Unproven.
    let mut b_torn = prefix2_ctrl;
    b_torn.completed_ops = 3;
    let torn_status = spec.flight.confirm(&prefix2_ctrl, &b_torn);
    assert!(matches!(torn_status, Retirement::UnsafeKeepPinned { .. }));
    assert_eq!(
        classify_observation(&spec, &prefix2_ctrl, &b_torn, c2, Some(2), expect2),
        Observation::Unproven
    );

    // Case C: RefusedNoInflight at gate boundary k=2 with initial=9 -> RECEIPT MUST be 13 (NOT 0!).
    let gate_fault_ctrl = Ctrl {
        state: p::STATE_FAULT,
        fault: p::FAULT_GATE_TIMEOUT,
        fault_detail: (p::STAGE_RING_EXEC << 24) | (2 << 16) | p::FAULT_GATE_TIMEOUT,
        fault_aux: 1,
        ack: 0,
        ..prefix2_ctrl
    };
    for (fault, aux) in [
        (p::FAULT_GATE_TIMEOUT, 2), // a different sequence
        (p::FAULT_BAD_GATE, 2),     // the blocked value
        (p::FAULT_BAD_GATE, 3),     // a valid next ticket
        (p::FAULT_BAD_GATE, p::GATE_CANCEL_TICKET),
    ] {
        let bad = Ctrl {
            fault,
            fault_detail: (p::STAGE_RING_EXEC << 24) | (2 << 16) | fault,
            fault_aux: aux,
            ..gate_fault_ctrl
        };
        assert!(matches!(
            spec.flight.confirm(&bad, &bad),
            Retirement::UnsafeKeepPinned { .. }
        ));
    }
    let rf = spec.flight.confirm(&gate_fault_ctrl, &gate_fault_ctrl);
    assert!(matches!(rf, Retirement::RefusedNoInflight { .. }));
    assert!(matches!(
        classify_observation(
            &spec,
            &gate_fault_ctrl,
            &gate_fault_ctrl,
            c2,
            Some(2),
            expect2
        ),
        Observation::RefusedAtPrefix { repeats: 2, .. }
    ));
    // A stale zero receipt is insufficient for a completed prefix.
    let wrong_zero = [0, 0, 0, 0, 0, 0, 2, 0];
    assert_eq!(
        classify_observation(
            &spec,
            &gate_fault_ctrl,
            &gate_fault_ctrl,
            wrong_zero,
            Some(2),
            expect2
        ),
        Observation::Unproven
    );

    // Case D: End-to-end FlightGuard with injected FAULT_SOB_OVERSHOOT MUST refuse release!
    let mut sim = SimBackend::new();
    sim.inject_sob_overshoot = Some(Role::Tx);
    sim.unproven_cap = Some(4);
    let simple_ring = RingBuilder::new(Role::Tx, 1)
        .hbm_window(SIM_HBM_BASE, DATA_BYTES, 128)
        .host_window(SIM_HOST_BASE, DATA_BYTES, 128)
        .repeat(1)
        .push(Desc {
            src: SIM_HOST_BASE,
            dst: SIM_HBM_BASE,
            bytes: PAGE,
            flags: Desc::make_flags(Direction::Host2Dev, false, false, 1),
            sob: RECEIPT_SOB,
            delta: 1,
        })
        .unwrap()
        .build()
        .unwrap();
    let mut guard = publish_for_test(&mut sim, Role::Tx, &simple_ring, 0).unwrap();
    assert!(drain_guard_for_test(&mut guard, Some(1), Some(0)).is_err());
    assert!(
        !guard.is_done(),
        "SOB overshoot must NEVER mark DMA buffers safe to release"
    );
    drop(guard);
}

#[test]
fn drop_path_cancels_active_gated_flight_and_never_deadlocks() {
    let make_gated = |seq: u32| {
        RingBuilder::new(Role::Tx, seq)
            .hbm_window(SIM_HBM_BASE, DATA_BYTES, 128)
            .host_window(SIM_HOST_BASE, DATA_BYTES, 128)
            .repeat(4)
            .gate_sob(GATE_SOB)
            .chunk_bytes(PAGE)
            .strides(2 * PAGE, 2 * PAGE)
            .push(Desc {
                src: SIM_HOST_BASE + u64::from(PAGE),
                dst: SIM_HBM_BASE + u64::from(PAGE),
                bytes: PAGE,
                flags: Desc::make_flags(Direction::Host2Dev, false, false, 0),
                sob: RECEIPT_SOB,
                delta: 2,
            })
            .unwrap()
            .build()
            .unwrap()
    };

    // Subtest A: Healthy peer -> Drop actively drives GATE_SOB 1 -> 32767 and TX cancels at k=1!
    let mut sim = SimBackend::new();
    fill_pattern(&mut sim.host, 0xaaaa_1111);
    fill_pattern(&mut sim.hbm, 0xbbbb_2222);
    let hbm_before = sim.hbm.clone();
    // Pre-set GATE_SOB = 1 via peer RX.
    let gate1 =
        build_gate_driver_ring(Role::Rx, 1, SIM_HBM_BASE, SIM_GATE_HOST_BASE, 0, 1).unwrap();
    let _ = sim.write_and_verify_ring_page(Role::Rx, &gate1);
    sim.counters[GATE_SLOT] = 1;
    let ring = make_gated(1);
    {
        let guard = publish_for_test(&mut sim, Role::Tx, &ring, 1).unwrap();
        // After publish, TX has executed k=0 and is blocked waiting for ticket 2!
        assert!(!guard.is_done());
        // Drop guard WITHOUT advancing gate — Drop MUST cancel via peer RX!
    }
    assert_eq!(sim.drop_cancel_events, vec![(Role::Tx, true)]);
    assert_eq!(sim.counters[GATE_SLOT], p::GATE_CANCEL_TICKET);
    assert_eq!(sim.counters[RECEIPT_SLOT], 2); // exact prefix k=1 * delta=2
    assert_eq!(sim.tx.ctrl.ack, 1);
    assert_eq!(sim.tx.ctrl.completed_ops, 1);
    assert_eq!(sim.tx.ctrl.fault, 0);
    // Verify lane 0 transferred, lanes 1..4 untouched!
    let mut expected_hbm = hbm_before;
    let mut host_copy = sim.host.clone();
    apply_ring_model(
        &ring,
        1,
        SIM_HOST_BASE,
        SIM_HBM_BASE,
        &mut host_copy,
        &mut expected_hbm,
    )
    .unwrap();
    assert_eq!(sim.hbm, expected_hbm);

    // Ticket 2 has physically posted, but its final page verification fails.
    // Cancellation must add 32767 - 2, not the delta from the cached ticket 1.
    let mut sim = SimBackend::new();
    sim.fail_page_after_publish = Some((Role::Rx, 2));
    let message = execute_ring(&mut sim, Role::Tx, &ring, GatePlan::OrderedAll, true)
        .unwrap_err()
        .to_string();
    assert!(message.contains("page mismatch"), "{message}");
    assert_eq!(sim.drop_cancel_events, vec![(Role::Tx, true)]);
    assert_eq!(sim.counters[GATE_SLOT], p::GATE_CANCEL_TICKET);
    assert_eq!(sim.tx.ctrl.ack, 1);
    assert_eq!(sim.tx.ctrl.fault, 0);
    assert_eq!(sim.rx.seq_publishes, 3);
    assert_eq!(sim.counters[RECEIPT_SLOT], 2 * sim.tx.ctrl.completed_ops);

    // Even a panic at publication must keep the peer and payload alive.
    let mut sim = SimBackend::new();
    sim.unwind_after_publish = Some(Role::Tx);
    let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        execute_ring(&mut sim, Role::Tx, &ring, GatePlan::OrderedAll, true)
    }));
    assert!(failure.is_err());
    assert_eq!(sim.drop_cancel_events, vec![(Role::Tx, true)]);
    assert_eq!(sim.tx.ctrl.ack, 1);
    assert_eq!(sim.tx.last, sim.tx.ctrl);
    assert_eq!(sim.counters[RECEIPT_SLOT], 2);

    // An overshoot is never evidence for another write. The production
    // guard would retain storage. Bound only this simulated failure.
    let mut sim = SimBackend::new();
    sim.unproven_cap = Some(1);
    sim.inject_sob_overshoot = Some(Role::Tx);
    sim.counters[GATE_SLOT] = 1;
    drop(publish_for_test(&mut sim, Role::Tx, &ring, 1).unwrap());
    assert_eq!(sim.tx.ctrl.fault, p::FAULT_SOB_OVERSHOOT);
    assert_eq!(sim.rx.seq_publishes, 0);
    assert!(sim.drop_cancel_events.is_empty());
    assert_ne!(sim.tx.last, sim.tx.ctrl);

    // Plausible for a four-iteration publication, impossible on ticket 1.
    for counts in [(1, 2), (2, 1), (2, 2)] {
        let mut sim = SimBackend::new();
        sim.unproven_cap = Some(1);
        sim.posted_counts = Some(counts);
        sim.counters[GATE_SLOT] = 1;
        drop(publish_for_test(&mut sim, Role::Tx, &ring, 1).unwrap());
        assert_eq!(sim.rx.seq_publishes, 0);
        assert!(sim.drop_cancel_events.is_empty());
    }

    for (lo, hi) in [(5, 4), (0, p::SOB_VAL_MAX + 1)] {
        let mut sim = SimBackend::new();
        sim.counters[RECEIPT_SLOT] = lo;
        assert!(super::flight::drive_gate_sob(&mut sim, Role::Rx, 0, 1, lo, hi).is_err());
        assert_eq!(sim.rx.seq_publishes, 0);
    }

    // Subtest B: Peer RX already faulted -> Drop tries cancel (fails gracefully) and
    // retires safely at firmware PDMA_FAULT_GATE_TIMEOUT boundary k=1 with ZERO hang!
    let mut sim = SimBackend::new();
    sim.counters[GATE_SLOT] = 1;
    sim.rx
        .fail_closed(p::FAULT_BAD_RING, p::STAGE_RING_PREFLIGHT, 0, 0);
    let ring = make_gated(1);
    {
        let _guard = publish_for_test(&mut sim, Role::Tx, &ring, 1).unwrap();
        // Drop while TX waits for ticket 2 and peer RX is faulted.
    }
    assert_eq!(sim.drop_cancel_events, vec![(Role::Tx, false)]);
    assert_eq!(sim.tx.ctrl.state, p::STATE_FAULT);
    assert_eq!(sim.tx.ctrl.fault, p::FAULT_GATE_TIMEOUT);
    assert_eq!(sim.tx.ctrl.completed_ops, 1);
    assert_eq!(sim.counters[RECEIPT_SLOT], 2);
}

#[test]
fn step_classifier_enforces_exact_step_budget_and_aborts_on_overshoot() {
    let before = SimWorker::new(Role::Rx).ctrl;
    let ring = RingBuilder::new(Role::Rx, 1)
        .hbm_window(SIM_HBM_BASE, DATA_BYTES, 128)
        .host_window(SIM_HOST_BASE, DATA_BYTES, 128)
        .repeat(4)
        .gate_sob(GATE_SOB)
        .chunk_bytes(PAGE)
        .strides(2 * PAGE, 2 * PAGE)
        .push(Desc {
            src: SIM_HBM_BASE + u64::from(PAGE),
            dst: SIM_HOST_BASE + u64::from(PAGE),
            bytes: PAGE + 128,
            flags: Desc::make_flags(Direction::Dev2Host, false, false, 11),
            sob: RECEIPT_SOB,
            delta: 2,
        })
        .unwrap()
        .build()
        .unwrap();
    let cmd = ControlPublication::ring_submit(1, SIM_RX_PAGE_CORE, 0).unwrap();
    let spec = FlightSpec::from_ring(Role::Rx, before, &ring, RECEIPT_SLOT, cmd).unwrap();
    let settled_k0 = Ctrl {
        seq: 1,
        mode: p::MODE_RING,
        ring_addr: SIM_RX_PAGE_CORE,
        ring_bytes: p::RING_BYTES as u32,
        completed_ops: 1,
        issued_chunks: 2,
        last_sob: RECEIPT_SOB,
        last_bytes: PAGE + 128,
        last_source: 1,
        ..before
    };
    assert_eq!(
        classify_step(&spec, 0, &settled_k0, [0, 0, 0, 0, 0, 0, 1, 2], &settled_k0),
        super::flight::StepStatus::Settled
    );
    // Every part of the generation and identity must survive unchanged,
    // even with the correct counters and two matching control samples.
    for i in 0..settled_k0.to_words().len() {
        if i == 7 {
            continue;
        } // heartbeat
        let mut words = settled_k0.to_words();
        words[i] ^= 1;
        let bad = Ctrl::from_words(words);
        assert_ne!(
            classify_step(&spec, 0, &bad, [0, 0, 0, 0, 0, 0, 1, 2], &bad),
            super::flight::StepStatus::Settled,
            "control word {i}"
        );
    }
    // Still waiting while SOB has not arrived yet.
    assert_eq!(
        classify_step(&spec, 0, &settled_k0, [0, 0, 0, 0, 0, 0, 1, 0], &settled_k0),
        super::flight::StepStatus::Waiting
    );
    // Overshoot in SOB or unrelated slot aborts immediately.
    assert_eq!(
        classify_step(&spec, 0, &settled_k0, [0, 0, 0, 0, 0, 0, 1, 3], &settled_k0),
        super::flight::StepStatus::Abort
    );
    assert_eq!(
        classify_step(&spec, 0, &settled_k0, [1, 0, 0, 0, 0, 0, 1, 2], &settled_k0),
        super::flight::StepStatus::Abort
    );
}

#[test]
fn watermark_and_gap_spill_negative_controls_catch_single_byte_corruption() {
    let mut sim = SimBackend::new();
    let mut host_ref = vec![0u8; DATA_BYTES as usize];
    let mut hbm_ref = vec![0u8; DATA_BYTES as usize];
    fill_pattern(&mut host_ref, 0x7777_0001);
    fill_pattern(&mut hbm_ref, 0x8888_0002);
    sim.host.copy_from_slice(&host_ref);
    sim.hbm.copy_from_slice(&hbm_ref);

    let ring = RingBuilder::new(Role::Tx, 1)
        .hbm_window(SIM_HBM_BASE, DATA_BYTES, 128)
        .host_window(SIM_HOST_BASE, DATA_BYTES, 128)
        .repeat(4)
        .gate_sob(GATE_SOB)
        .chunk_bytes(PAGE)
        .strides(2 * PAGE, 2 * PAGE)
        .push(Desc {
            src: SIM_HOST_BASE + u64::from(PAGE),
            dst: SIM_HBM_BASE + u64::from(PAGE),
            bytes: PAGE + 128,
            flags: Desc::make_flags(Direction::Host2Dev, false, false, 0),
            sob: RECEIPT_SOB,
            delta: 2,
        })
        .unwrap()
        .build()
        .unwrap();
    let flight = execute_ring(
        &mut sim,
        Role::Tx,
        &ring,
        GatePlan::OrderedCancelAfter(2),
        true,
    )
    .unwrap();
    assert_eq!(flight.repeats, 2);
    assert_eq!(flight.ops, 2);
    assert_eq!(flight.chunks, 4);
    apply_ring_model(
        &ring,
        2,
        SIM_HOST_BASE,
        SIM_HBM_BASE,
        &mut host_ref,
        &mut hbm_ref,
    )
    .unwrap();
    assert_eq!(sim.hbm, hbm_ref);

    // Every single critical zone must differ if even 1 byte is corrupted:
    let critical_offsets = [
        0usize,                         // leading outer guard
        (PAGE + PAGE + 128) as usize,   // inter-lane stride gap after lane 0
        (PAGE + 2 * 2 * PAGE) as usize, // cancelled suffix lane 2
        (PAGE + 3 * 2 * PAGE) as usize, // cancelled suffix lane 3
        (DATA_BYTES - 1) as usize,      // trailing outer guard
    ];
    for off in critical_offsets {
        let mut mutated = hbm_ref.clone();
        mutated[off] ^= 1;
        assert_ne!(
            sim.hbm, mutated,
            "corruption at byte {off} must be observable"
        );
    }

    // Command page readback catches 1-word corruption in trailing zero area.
    sim.tx.page[p::RING_WORDS + 5] ^= 1;
    assert!(sim.verify_ring_page(Role::Tx, &ring).is_err());
}

#[test]
fn unexpected_early_prefix_releases_safely_and_returns_error() {
    let before = SimWorker::new(Role::Tx).ctrl;
    let ring = RingBuilder::new(Role::Tx, 1)
        .hbm_window(SIM_HBM_BASE, DATA_BYTES, 128)
        .host_window(SIM_HOST_BASE, DATA_BYTES, 128)
        .repeat(4)
        .gate_sob(GATE_SOB)
        .chunk_bytes(PAGE)
        .strides(2 * PAGE, 2 * PAGE)
        .push(Desc {
            src: SIM_HOST_BASE + u64::from(PAGE),
            dst: SIM_HBM_BASE + u64::from(PAGE),
            bytes: PAGE,
            flags: Desc::make_flags(Direction::Host2Dev, false, false, 1),
            sob: RECEIPT_SOB,
            delta: 2,
        })
        .unwrap()
        .build()
        .unwrap();
    let cmd = ControlPublication::ring_submit(1, SIM_TX_PAGE_CORE, 0).unwrap();
    let spec = FlightSpec::from_ring(Role::Tx, before, &ring, RECEIPT_SLOT, cmd).unwrap();

    // Firmware cleanly retired at prefix=1 (ops=1, chunks=1, RECEIPT=2, GATE=32767),
    // while caller expected repeats=4 and gate=4 -> CompletedUnexpected (safe to unpin,
    // returns Err to caller instead of deadlocking!).
    let early_ctrl = Ctrl {
        seq: 1,
        ack: 1,
        mode: p::MODE_RING,
        ring_addr: SIM_TX_PAGE_CORE,
        ring_bytes: p::RING_BYTES as u32,
        completed_ops: 1,
        issued_chunks: 1,
        last_sob: RECEIPT_SOB,
        last_bytes: PAGE,
        last_source: (1 << 8) | 1,
        ..before
    };
    let obs = classify_observation(
        &spec,
        &early_ctrl,
        &early_ctrl,
        [0, 0, 0, 0, 0, 0, p::GATE_CANCEL_TICKET, 2],
        Some(4),
        CounterExpectation {
            gate_value: Some(4),
            peer_receipt_range: None,
        },
    );
    assert!(matches!(
        obs,
        Observation::CompletedUnexpected {
            repeats: 1,
            ops: 1,
            chunks: 1,
            ..
        }
    ));

    // Also verify exact-expected-count mismatch on end-to-end guard marks done=true
    // (no live hang) and returns Err.
    let mut sim = SimBackend::new();
    sim.counters[GATE_SLOT] = p::GATE_CANCEL_TICKET;
    let mut guard = publish_for_test(&mut sim, Role::Tx, &ring, p::GATE_CANCEL_TICKET).unwrap();
    let res = drain_guard_for_test(&mut guard, Some(4), Some(4));
    assert!(res.is_err());
    assert!(
        guard.is_done(),
        "physically proven early cancel must unpin safely and return Err"
    );
}

#[test]
fn ungated_flight_rejects_any_nonzero_gate_slot_bit_and_peer_unwind_recovers() {
    let before = SimWorker::new(Role::Tx).ctrl;
    let ungated = RingBuilder::new(Role::Tx, 1)
        .hbm_window(SIM_HBM_BASE, DATA_BYTES, 128)
        .host_window(SIM_HOST_BASE, DATA_BYTES, 128)
        .repeat(2)
        .chunk_bytes(PAGE)
        .strides(2 * PAGE, 2 * PAGE)
        .push(Desc {
            src: SIM_HOST_BASE + u64::from(PAGE),
            dst: SIM_HBM_BASE + u64::from(PAGE),
            bytes: PAGE,
            flags: Desc::make_flags(Direction::Host2Dev, false, false, 0),
            sob: RECEIPT_SOB,
            delta: 1,
        })
        .unwrap()
        .build()
        .unwrap();
    let cmd = ControlPublication::ring_submit(1, SIM_TX_PAGE_CORE, 0).unwrap();
    let spec = FlightSpec::from_ring(Role::Tx, before, &ungated, RECEIPT_SLOT, cmd).unwrap();
    let clean = Ctrl {
        seq: 1,
        ack: 1,
        mode: p::MODE_RING,
        ring_addr: SIM_TX_PAGE_CORE,
        ring_bytes: p::RING_BYTES as u32,
        completed_ops: 2,
        issued_chunks: 2,
        last_sob: RECEIPT_SOB,
        last_bytes: PAGE,
        last_source: (1 << 8) | 1,
        ..before
    };
    let refused = Ctrl {
        state: p::STATE_FAULT,
        fault: p::FAULT_BAD_RING,
        fault_detail: (p::STAGE_RING_PREFLIGHT << 24) | p::FAULT_BAD_RING,
        seq: 1,
        mode: p::MODE_RING,
        ring_addr: SIM_TX_PAGE_CORE,
        ring_bytes: p::RING_BYTES as u32,
        ..before
    };
    for bit in 0..32 {
        let mut bad_clean = [0, 0, 0, 0, 0, 0, 0, 2];
        bad_clean[GATE_SLOT] = 1 << bit;
        for gate_value in [Some(0), None] {
            assert_eq!(
                classify_observation(
                    &spec,
                    &clean,
                    &clean,
                    bad_clean,
                    Some(2),
                    CounterExpectation {
                        gate_value,
                        peer_receipt_range: None,
                    }
                ),
                Observation::Unproven,
                "ungated clean flight must reject GATE_SLOT bit {bit} with gate_value={gate_value:?}"
            );
        }
        let mut bad_refused = [0; 8];
        bad_refused[GATE_SLOT] = 1 << bit;
        assert_eq!(
            classify_observation(
                &spec,
                &refused,
                &refused,
                bad_refused,
                None,
                CounterExpectation {
                    gate_value: None,
                    peer_receipt_range: None,
                }
            ),
            Observation::Unproven,
            "ungated refused flight must reject GATE_SLOT bit {bit}"
        );
    }

    // Peer unwind at pre-gate publication drains peer before target ever publishes.
    let gated = RingBuilder::new(Role::Tx, 1)
        .hbm_window(SIM_HBM_BASE, DATA_BYTES, 128)
        .host_window(SIM_HOST_BASE, DATA_BYTES, 128)
        .repeat(4)
        .gate_sob(GATE_SOB)
        .chunk_bytes(PAGE)
        .strides(2 * PAGE, 2 * PAGE)
        .push(ungated.entry[0])
        .unwrap()
        .build()
        .unwrap();
    let mut sim = SimBackend::new();
    sim.unwind_after_publish = Some(Role::Rx);
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        execute_ring(&mut sim, Role::Tx, &gated, GatePlan::OrderedAll, true)
    }));
    assert!(res.is_err());
    assert_eq!(sim.rx.ctrl.ack, 1);
    assert_eq!(sim.tx.seq_publishes, 0);
}
