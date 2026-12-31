// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline BAR0 MMIO word-count verification and fail-closed audit tests
//! driving the real [`SessionCore::arm_checked`] and [`SessionCore::submit_report`]
//! logic on a counting fake fabric.

use super::*;
use g2cf_proto::network::{
    prog::{PROG_OP_ABORT, PROG_OP_LAUNCH, PROG_STATE_ABORTING, PROG_STATE_IDLE, PROG_STATE_RUNNING},
    sm2::{
        NET_ARR_OFFSET, NET_MON_COUNT, NET_SOB_COUNT, NET_TRIG_OFFSET,
        expected_armed_mon_status_queue,
    },
    topology::HLS2_INTERNAL_MASK,
};
use std::cell::RefCell;

mod missing_sender;

/// Exact BAR0 UC MMIO read/write counters matching live `NicDccmMap` + `Sm2Bank` widths.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct MmioCounts {
    ctrl_full_calls: usize,           // 32 words
    ctrl_status_calls: usize,         // 2 words
    prog_ctrl_full_calls: usize,      // 16 words
    prog_idle_snapshot_calls: usize,  // 5 words
    prog_run_status_calls: usize,     // 2 words
    prog_armed_status_calls: usize,   // 4 words
    prog_done_status_calls: usize,    // 2 words
    prog_completion_counts_calls: usize, // 3 words
    prog_dir_entry_calls: usize,      // 8 words
    prog_dir_header_calls: usize,     // 2 words
    prog_markers_calls: usize,        // 8 words
    sob_read_calls: usize,            // 1 word
    sob_clear_readback_calls: usize,  // 1 word (Sm2Bank::clear_sob writes 0 + reads back 1 word)
    mon_status_calls: usize,          // 1 word
    audit_pool_monitors_calls: usize, // 48 words (NET_MON_COUNT)
    prog_cmd_writes: usize,           // 16 words written
    prog_arm_writes: usize,           // 1 word written
}

impl MmioCounts {
    const fn total_read_words(&self) -> usize {
        self.ctrl_full_calls * 32
            + self.ctrl_status_calls * 2
            + self.prog_ctrl_full_calls * 16
            + self.prog_idle_snapshot_calls * 5
            + self.prog_run_status_calls * 2
            + self.prog_armed_status_calls * 4
            + self.prog_done_status_calls * 2
            + self.prog_completion_counts_calls * 3
            + self.prog_dir_entry_calls * 8
            + self.prog_dir_header_calls * 2
            + self.prog_markers_calls * 8
            + self.sob_read_calls
            + self.sob_clear_readback_calls
            + self.mon_status_calls
            + self.audit_pool_monitors_calls * (NET_MON_COUNT as usize)
    }
}

/// Exact baseline (`634b350`) BAR0 read-word counts for 1-poll arm + submit
/// (excluding the drain loop's 1-port sample) on `n_cards` cards with `n_ports`
/// active ports and `n_triggers` residual trigger SOBs per card.
const fn baseline_634b350_arm_read_words(n_cards: usize, n_ports: usize) -> usize {
    // Per card: 48 monitor reads + 64 SOB reads.
    // Per port: 16 ProgCtrl + 8 ProgDirEntry + (2 CtrlStatus + 16 ProgCtrl + 1 MonStatus) first-arm.
    n_cards * (48 + 64) + n_ports * (16 + 8 + 2 + 16 + 1)
}

const fn baseline_634b350_submit_read_words(
    n_cards: usize,
    n_ports: usize,
    n_triggers_per_card: usize,
) -> usize {
    // Pre-submit per port: 2 CtrlStatus + 16 ProgCtrl.
    // Post-drain per port: (32 Ctrl + 16 ProgCtrl) wait_port_prog_idle + 8 markers + 1 ACK wait.
    // Post-drain per card: 48 monitors + 64 SOBs + 33 redundant pre-clear reads + clear readbacks.
    let active_ports_per_card = n_ports / n_cards;
    let clear_readbacks = n_cards * (active_ports_per_card + n_triggers_per_card);
    n_ports * (2 + 16 + 32 + 16 + 8 + 1) + n_cards * (48 + 64 + 33) + clear_readbacks
}

struct FakePortState {
    ctrl: n::Ctrl,
    prog_ctrl: ProgCtrl,
    prog_cmd: ProgCmd,
    dir: [ProgDirEntry; 24],
    markers: [u32; 8],
    sub_nic: u8,
    expected_acks: u32,
}

struct FakeCardState {
    sobs: [u32; NET_SOB_COUNT as usize],
    mon_status: [u32; NET_MON_COUNT as usize],
    ports: BTreeMap<u8, FakePortState>,
    cg_seq: u64,
    cg_done: u64,
    span_ticks: (u64, (u32, u32)),
}

#[derive(Clone, Copy, Debug)]
enum InjectFault {
    None,
    /// Fault one port right during the first-arm wait.
    FirstArmFault { card: usize, hw: u8 },
    /// Fault one port mid-compute-drain (before compute CG retires).
    MidDrainFault { card: usize, hw: u8 },
    /// Leave a non-zero ring marker after port reaches IDLE.
    DirtyMarker { card: usize, hw: u8, slot: usize },
    /// Report wrong `completed_exchanges` after port reaches IDLE.
    WrongCompletedCount { card: usize, hw: u8 },
    /// Report wrong `pulses` delta after port reaches IDLE.
    WrongPulses { card: usize, hw: u8 },
    /// Overshoot `local_ack_sob` after port reaches IDLE.
    AckOvershoot { card: usize, hw: u8 },
    /// Leave a residual arrival/upper SOB after compute drain.
    PostDrainResidualSob { card: usize, idx: u32 },
    /// Leave a residual trigger SOB mismatch after compute drain.
    PostDrainBadTrigger { card: usize, idx: u32 },
    /// Leave an active port monitor armed after compute drain.
    PostDrainArmedMonitor { card: usize, hw: u8 },
}

struct FakeQueue {
    pending: bool,
    target: u64,
    stats: ExchangeQueueStats,
}

struct CountingFakeFabric {
    cards: Vec<FakeCardState>,
    counts: RefCell<MmioCounts>,
    qps_destroyed: bool,
    expected_triggers: [u32; 9],
    fault: InjectFault,
    fault_applied: bool,
    /// Optional delay in `wait_compute_cg` rounds before retiring compute CGs.
    drain_rounds_before_retire: u32,
    drain_rounds_seen: u32,
    /// Cards whose compute never retires by itself (a missing contribution).
    waiting: Vec<usize>,
    /// Card whose compute does not retire during teardown either.
    undrainable: Option<usize>,
}

impl CountingFakeFabric {
    fn new(plan: &ProgExchangePlan, expected_triggers: [u32; 9]) -> Self {
        let n_cards = plan.modules.len();
        let mut cards = Vec::with_capacity(n_cards);
        for c in 0..n_cards {
            let mut ports = BTreeMap::new();
            for p in plan.active_ports_from(c) {
                let hw = p.link.local_port;
                ports.insert(
                    hw,
                    FakePortState {
                        ctrl: n::Ctrl {
                            magic: n::MAGIC,
                            abi: n::ABI,
                            caps: n::caps(n::NIC_UP) | CAP_WTD | CAP_WTD_PROG,
                            state: n::READY,
                            fault: 0,
                            arc: 45 + u32::from(hw),
                            role: n::NIC_UP,
                            ..n::Ctrl::default()
                        },
                        prog_ctrl: ProgCtrl {
                            state: PROG_STATE_IDLE,
                            active_prog: u32::MAX,
                            ..ProgCtrl::default()
                        },
                        prog_cmd: ProgCmd::default(),
                        dir: [ProgDirEntry::default(); 24],
                        markers: [0; 8],
                        sub_nic: p.sub_nic,
                        expected_acks: 1,
                    },
                );
            }
            cards.push(FakeCardState {
                sobs: [0; NET_SOB_COUNT as usize],
                mon_status: [0x200; NET_MON_COUNT as usize],
                ports,
                cg_seq: 0,
                cg_done: 0,
                span_ticks: (
                    500 + (c as u64) * 25,
                    (10_000 + (c as u32) * 100, 10_500 + (c as u32) * 125),
                ),
            });
        }
        Self {
            cards,
            counts: RefCell::new(MmioCounts::default()),
            qps_destroyed: false,
            expected_triggers,
            fault: InjectFault::None,
            fault_applied: false,
            drain_rounds_before_retire: 0,
            drain_rounds_seen: 0,
            waiting: Vec::new(),
            undrainable: None,
        }
    }

    fn take_counts(&self) -> MmioCounts {
        std::mem::take(&mut *self.counts.borrow_mut())
    }

    fn complete_all_ports(&mut self) {
        let n_cards = self.cards.len();
        for c in 0..n_cards {
            let hw_list: Vec<u8> = self.cards[c].ports.keys().copied().collect();
            for hw in hw_list {
                let port = self.cards[c].ports.get_mut(&hw).unwrap();
                if port.prog_ctrl.state != PROG_STATE_RUNNING {
                    continue;
                }
                let slot = port.prog_ctrl.active_prog as usize;
                let count = port.dir[slot].count;
                let mut completed = count;
                let mut pulse_delta = u64::from(count);
                let mut ack = port.expected_acks;
                match self.fault {
                    InjectFault::DirtyMarker { card, hw: fhw, slot: mslot }
                        if card == c && fhw == hw =>
                    {
                        port.markers[mslot] = 0x1234;
                    }
                    InjectFault::WrongCompletedCount { card, hw: fhw }
                        if card == c && fhw == hw =>
                    {
                        completed = count.saturating_sub(1);
                    }
                    InjectFault::WrongPulses { card, hw: fhw } if card == c && fhw == hw => {
                        pulse_delta = u64::from(count) + 1;
                    }
                    InjectFault::AckOvershoot { card, hw: fhw } if card == c && fhw == hw => {
                        ack += 1;
                    }
                    _ => {}
                }
                let next_pulses = port.prog_ctrl.pulses() + pulse_delta;
                port.prog_ctrl.completed_exchanges = completed;
                port.prog_ctrl.pulses_lo = next_pulses as u32;
                port.prog_ctrl.pulses_hi = (next_pulses >> 32) as u32;
                port.prog_ctrl.state = PROG_STATE_IDLE;
                port.prog_ctrl.complete = port.prog_ctrl.issued;
                self.cards[c].sobs[usize::from(hw)] = ack;
                let keep_armed = matches!(
                    self.fault,
                    InjectFault::PostDrainArmedMonitor { card, hw: fhw }
                        if card == c && fhw == hw
                );
                if !keep_armed {
                    self.cards[c].mon_status[usize::from(hw)] = 0x200;
                }
            }
            for (t, &v) in self.expected_triggers.iter().enumerate() {
                self.cards[c].sobs[NET_TRIG_OFFSET as usize + t] = v;
            }
            match self.fault {
                InjectFault::PostDrainResidualSob { card, idx } if card == c => {
                    self.cards[c].sobs[idx as usize] = 1;
                }
                InjectFault::PostDrainBadTrigger { card, idx } if card == c => {
                    self.cards[c].sobs[idx as usize] ^= 1;
                }
                _ => {}
            }
        }
    }
}

impl ProgExchangeFabric for CountingFakeFabric {
    fn card_count(&self) -> usize {
        self.cards.len()
    }
    fn hbm_va(&self, card: usize) -> u64 {
        0x1001_6000_2000_0000 + (card as u64) * 0x4000_0000
    }
    fn hbm_bytes(&self, _card: usize) -> u32 {
        64 << 20
    }
    fn shared_device_va(&self, card: usize) -> u64 {
        0x1001_6000_5000_0000 + (card as u64) * 0x0400_0000
    }
    fn shared_core_addr(&self, _card: usize) -> u32 {
        0x5000_0000
    }
    fn shared_bytes(&self, _card: usize) -> u64 {
        32 << 20
    }
    fn qpn(&self, src: usize, dst: usize, sub: u8) -> Result<u32> {
        Ok(100 + (src as u32) * 32 + (dst as u32) * 4 + u32::from(sub))
    }
    fn read_ctrl(&self, card: usize, hw_port: u8) -> Result<n::Ctrl> {
        self.counts.borrow_mut().ctrl_full_calls += 1;
        Ok(self.cards[card].ports[&hw_port].ctrl)
    }
    fn read_ctrl_status(&self, card: usize, hw_port: u8) -> Result<(u32, u32)> {
        self.counts.borrow_mut().ctrl_status_calls += 1;
        let c = &self.cards[card].ports[&hw_port].ctrl;
        Ok((c.state, c.fault))
    }
    fn read_prog_ctrl(&self, card: usize, hw_port: u8) -> Result<ProgCtrl> {
        self.counts.borrow_mut().prog_ctrl_full_calls += 1;
        Ok(self.cards[card].ports[&hw_port].prog_ctrl)
    }
    fn read_prog_idle_snapshot(&self, card: usize, hw_port: u8) -> Result<(u32, u32, u32, u64)> {
        self.counts.borrow_mut().prog_idle_snapshot_calls += 1;
        let pc = &self.cards[card].ports[&hw_port].prog_ctrl;
        Ok((pc.arm, pc.complete, pc.state, pc.pulses()))
    }
    fn read_prog_run_status(&self, card: usize, hw_port: u8) -> Result<(u32, u32)> {
        self.counts.borrow_mut().prog_run_status_calls += 1;
        let pc = &self.cards[card].ports[&hw_port].prog_ctrl;
        Ok((pc.issued, pc.state))
    }
    fn read_prog_armed_status(&self, card: usize, hw_port: u8) -> Result<(u32, u32, u32, u32)> {
        self.counts.borrow_mut().prog_armed_status_calls += 1;
        let pc = &self.cards[card].ports[&hw_port].prog_ctrl;
        Ok((pc.issued, pc.active_prog, pc.active_gen, pc.state))
    }
    fn read_prog_done_status(&self, card: usize, hw_port: u8) -> Result<(u32, u32)> {
        self.counts.borrow_mut().prog_done_status_calls += 1;
        let pc = &self.cards[card].ports[&hw_port].prog_ctrl;
        Ok((pc.complete, pc.state))
    }
    fn read_prog_completion_counts(&self, card: usize, hw_port: u8) -> Result<(u32, u64)> {
        self.counts.borrow_mut().prog_completion_counts_calls += 1;
        let pc = &self.cards[card].ports[&hw_port].prog_ctrl;
        Ok((pc.completed_exchanges, pc.pulses()))
    }
    fn read_prog_dir_entry(&self, card: usize, hw_port: u8, prog_id: u32) -> Result<ProgDirEntry> {
        self.counts.borrow_mut().prog_dir_entry_calls += 1;
        Ok(self.cards[card].ports[&hw_port].dir[prog_id as usize])
    }
    fn read_prog_dir_header(&self, card: usize, hw_port: u8, prog_id: u32) -> Result<(u32, u32)> {
        self.counts.borrow_mut().prog_dir_header_calls += 1;
        let d = &self.cards[card].ports[&hw_port].dir[prog_id as usize];
        Ok((d.prog_gen, d.valid))
    }
    fn read_prog_markers(&self, card: usize, hw_port: u8) -> Result<[u32; 8]> {
        self.counts.borrow_mut().prog_markers_calls += 1;
        Ok(self.cards[card].ports[&hw_port].markers)
    }
    fn write_owner(&mut self, _card: usize, _hw_port: u8, _owner: n::Owner) -> Result<()> {
        Ok(())
    }
    fn write_wtd_lease(&mut self, _card: usize, _hw_port: u8, _lease: WtdLease) -> Result<()> {
        Ok(())
    }
    fn write_mode(&mut self, _card: usize, _hw_port: u8, _mode: u32) -> Result<()> {
        Ok(())
    }
    fn publish_bind(&mut self, _card: usize, _hw_port: u8, _cookie: u32) -> Result<()> {
        Ok(())
    }
    fn write_wtd_cmd(&mut self, _card: usize, _hw_port: u8, _cmd: WtdCmd) -> Result<()> {
        Ok(())
    }
    fn publish_wtd_arm(&mut self, _card: usize, _hw_port: u8, _seq: u32) -> Result<()> {
        Ok(())
    }
    fn read_wtd_complete(&self, _card: usize, _hw_port: u8) -> Result<u32> {
        Ok(0)
    }
    fn write_prog_cmd(&mut self, card: usize, hw_port: u8, cmd: ProgCmd) -> Result<()> {
        self.counts.borrow_mut().prog_cmd_writes += 1;
        self.cards[card].ports.get_mut(&hw_port).unwrap().prog_cmd = cmd;
        Ok(())
    }
    fn publish_prog_arm(&mut self, card: usize, hw_port: u8, seq: u32) -> Result<()> {
        self.counts.borrow_mut().prog_arm_writes += 1;
        let sub_nic;
        let mut arm_mon = false;
        {
            let port = self.cards[card].ports.get_mut(&hw_port).unwrap();
            port.prog_ctrl.arm = seq;
            sub_nic = port.sub_nic;
            match port.prog_cmd.op {
                PROG_OP_LAUNCH => {
                    if matches!(
                        self.fault,
                        InjectFault::FirstArmFault { card: fc, hw: fhw }
                            if fc == card && fhw == hw_port
                    ) {
                        port.ctrl.state = n::FAULT;
                        port.ctrl.fault = 7;
                    } else {
                        let slot = port.prog_cmd.prog_id as usize;
                        let ent = port.dir[slot];
                        if ent.valid != 1 || ent.prog_gen != port.prog_cmd.prog_gen {
                            port.ctrl.state = n::FAULT;
                            port.ctrl.fault = 2;
                        } else {
                            port.prog_ctrl.issued = seq;
                            port.prog_ctrl.active_prog = port.prog_cmd.prog_id;
                            port.prog_ctrl.active_gen = port.prog_cmd.prog_gen;
                            port.prog_ctrl.completed_exchanges = 0;
                            port.prog_ctrl.state = PROG_STATE_RUNNING;
                            arm_mon = true;
                        }
                    }
                }
                PROG_OP_ABORT => {
                    port.prog_ctrl.issued = seq;
                    port.prog_ctrl.state = PROG_STATE_ABORTING;
                    port.prog_ctrl.state = PROG_STATE_IDLE;
                    port.prog_ctrl.complete = seq;
                }
                _ => {}
            }
        }
        if arm_mon {
            let watched_sob = NET_SOB_BASE + NET_TRIG_OFFSET + 3 * u32::from(sub_nic);
            self.cards[card].mon_status[usize::from(hw_port)] =
                expected_armed_mon_status_queue(watched_sob);
        }
        Ok(())
    }
    fn read_sob(&self, card: usize, idx: u32) -> Result<u32> {
        self.counts.borrow_mut().sob_read_calls += 1;
        Ok(self.cards[card].sobs[idx as usize])
    }
    fn write_sob(&mut self, card: usize, idx: u32, raw_val: u32) -> Result<()> {
        self.cards[card].sobs[idx as usize] = raw_val & SOB_MAX_VAL;
        Ok(())
    }
    fn clear_sob(&mut self, card: usize, idx: u32) -> Result<()> {
        self.cards[card].sobs[idx as usize] = 0;
        // Mirrors live Sm2Bank::clear_sob which writes 0 and reads back 1 word.
        self.counts.borrow_mut().sob_clear_readback_calls += 1;
        Ok(())
    }
    fn clear_all_sobs(&mut self, card: usize) -> Result<()> {
        self.cards[card].sobs.fill(0);
        Ok(())
    }
    fn read_mon_status(&self, card: usize, mon_idx: u32) -> Result<u32> {
        self.counts.borrow_mut().mon_status_calls += 1;
        Ok(self.cards[card].mon_status[mon_idx as usize])
    }
    fn configure_monitor_unarmed(&mut self, _card: usize, _cfg: MonitorArmConfig) -> Result<u32> {
        Ok(0)
    }
    fn retire_nic_monitors_only(&mut self, card: usize) -> Result<usize> {
        self.cards[card].mon_status[..24].fill(0x200);
        Ok(0)
    }
    fn retire_armed_monitors(&mut self, card: usize) -> Result<usize> {
        self.cards[card].mon_status.fill(0x200);
        Ok(0)
    }
    fn audit_pool_monitors_idle(&self, card: usize) -> Result<Vec<u32>> {
        self.counts.borrow_mut().audit_pool_monitors_calls += 1;
        for (i, &st) in self.cards[card].mon_status.iter().enumerate() {
            if !g2cf_proto::network::sm2::is_mon_status_idle(st) {
                return Err(format!("card {card} monitor {i} not idle: {st:#x}").into());
            }
        }
        Ok(self.cards[card].mon_status.to_vec())
    }
    fn upload(&mut self, _card: usize, _dst_va: u64, _data: &[u8]) -> Result<()> {
        Ok(())
    }
    fn download(&mut self, _card: usize, _src_va: u64, bytes: usize) -> Result<Vec<u8>> {
        Ok(vec![0; bytes])
    }
    fn upload_compute_edma_programs(
        &mut self,
        _card: usize,
        _shared_offset: u64,
        _programs: &[Vec<u32>; 5],
    ) -> Result<Job> {
        Err("unused".into())
    }
    fn dispatch_compute_edma_chain(&mut self, _card: usize, _jobs: &[Job]) -> Result<u64> {
        Err("unused".into())
    }
    fn wait_compute_cg(&mut self, card: usize, target: u64, _timeout: Duration) -> Result<bool> {
        if matches!(self.fault, InjectFault::MidDrainFault { .. }) && !self.fault_applied {
            if let InjectFault::MidDrainFault { card: fc, hw: fhw } = self.fault {
                let p = self.cards[fc].ports.get_mut(&fhw).unwrap();
                p.ctrl.state = n::FAULT;
                p.ctrl.fault = 11;
                self.fault_applied = true;
            }
            return Ok(false);
        }
        if self.drain_rounds_seen < self.drain_rounds_before_retire {
            self.drain_rounds_seen += 1;
            return Ok(false);
        }
        if self.waiting.contains(&card) {
            return Ok(false);
        }
        if self.cards[card].cg_done < target {
            self.cards[card].cg_done = target;
            if self.cards.iter().all(|c| c.cg_done == c.cg_seq) {
                self.complete_all_ports();
            }
        }
        Ok(self.cards[card].cg_done == target)
    }
    fn drain_compute_cg(&mut self, card: usize, target: u64, _timeout: Duration) -> Result<bool> {
        if self.undrainable == Some(card) {
            return Ok(false);
        }
        self.cards[card].cg_done = target;
        Ok(true)
    }
    fn destroy_all_qps(&mut self) {
        self.qps_destroyed = true;
    }
    fn check_async_errors(&self, _card: usize) -> Result<()> {
        Ok(())
    }
    fn verify_non_interference(&self) -> Result<()> {
        Ok(())
    }
    fn check_stop(&self) -> Result<()> {
        Ok(())
    }
}

impl SessionFabric for CountingFakeFabric {
    type Queue = FakeQueue;
    type Baseline = ();
    type SpanState = (u64, (u32, u32));

    fn prepare_compute(
        &mut self,
        card: usize,
        _image: &ExchangeImage,
        span_timestamps: bool,
    ) -> Result<PreparedCompute<Self::Queue, Self::Baseline, Self::SpanState>> {
        let next_target = self.cards[card].cg_seq + 8;
        let queue = FakeQueue {
            pending: true,
            target: next_target,
            stats: ExchangeQueueStats {
                submissions: 1,
                empty_refills: 0,
                peak_credits: 8,
                peak_ring_bytes: 1024,
            },
        };
        let span = span_timestamps.then_some(self.cards[card].span_ticks);
        Ok(PreparedCompute { queue, baseline: (), span })
    }

    fn queue_pending(queue: &Self::Queue) -> bool {
        queue.pending
    }

    fn submit_compute(
        &mut self,
        card: usize,
        queue: &mut Self::Queue,
        active: &mut Option<u64>,
    ) -> Result<bool> {
        if !queue.pending {
            return Ok(false);
        }
        queue.pending = false;
        self.cards[card].cg_seq = queue.target;
        *active = Some(queue.target);
        Ok(true)
    }

    fn verify_compute(
        &mut self,
        _card: usize,
        _target: u64,
        _image: &ExchangeImage,
        _baseline: &Self::Baseline,
    ) -> Result<()> {
        Ok(())
    }

    fn clear_compute(&self, _card: usize, _image: &ExchangeImage) -> Result<()> {
        Ok(())
    }

    fn queue_stats(queue: &Self::Queue) -> ExchangeQueueStats {
        queue.stats
    }

    fn read_device_span(
        &mut self,
        _card: usize,
        state: Self::SpanState,
    ) -> Result<(u64, (u32, u32))> {
        Ok(state)
    }

    fn card_healthy(&self, _card: usize) -> bool {
        true
    }
}

/// Build a synthetic `SessionCore<CountingFakeFabric>` with `n_cards` cards and
/// `slot` (plus optional second slot) pre-registered, matching live `ExchangeSession`.
fn build_fake_core(
    n_cards: usize,
    steps: u32,
    slots_to_register: &[usize],
) -> SessionCore<CountingFakeFabric> {
    let modules: Vec<u8> = (0..n_cards as u8).collect();
    let scale = if n_cards > 4 {
        ExchangeScale::QualifyFiveToEight
    } else {
        ExchangeScale::Standard
    };
    let topology = ExchangeSession::topology(&modules, 30, scale).unwrap();
    // Residual triggers for 3 active lanes on bank `(steps - 1) % 3`.
    let mut expected_triggers = [0u32; 9];
    let last_bank = ((steps - 1) % 3) as usize;
    expected_triggers[last_bank] = 1;
    expected_triggers[3 + last_bank] = 1;
    expected_triggers[6 + last_bank] = 1;

    let mut fab = CountingFakeFabric::new(&topology, expected_triggers);
    let mut bindings = Bindings::new();
    for p in &topology.active_ports {
        let hw = u32::from(p.link.local_port);
        let qpn = fab.qpn(p.src_card, p.dst_card, p.sub_nic).unwrap();
        let src_va = fab.hbm_va(p.src_card);
        let dst_va = fab.hbm_va(p.dst_card);
        let owner = n::Owner {
            cookie: 1,
            role: n::NIC_UP,
            arc: 45 + hw,
            rank: (HLS2_INTERNAL_MASK & ((1 << hw) - 1)).count_ones(),
            engines: HLS2_INTERNAL_MASK.count_ones(),
            queue_mask: 3,
            up_ports: HLS2_INTERNAL_MASK,
            slot: hw,
            qpn,
            peer: u32::from(modules[p.dst_card]),
            pool_lo: src_va as u32,
            pool_hi: (src_va >> 32) as u32,
            pool_bytes: fab.hbm_bytes(p.src_card),
            sob_lbw: g2cf_proto::network::sm2::SM2_BASE_LBW + 4 * (NET_SOB_BASE + NET_TRIG_OFFSET),
            sob_count: 40,
            ..n::Owner::default()
        };
        let lease = WtdLease {
            magic: WTD_MAGIC,
            abi: n::ABI,
            cookie: 1,
            local_ack_sob: local_ack_sob_for_port(hw),
            remote_pool_lo: dst_va as u32,
            remote_pool_hi: (dst_va >> 32) as u32,
            remote_pool_bytes: fab.hbm_bytes(p.dst_card),
            remote_sob_lbw: PROG_ARR0_LBW,
            remote_sob_count: 2,
            peer_module: owner.peer,
            peer_port: u32::from(p.link.remote_port),
            wq_size: DEFAULT_WQ_SIZE,
            timeout_polls: WTD_MAX_TIMEOUT,
            ..WtdLease::default()
        };
        bindings.insert((p.src_card, p.link.local_port), (owner, lease, qpn));
    }

    // Minimal compiled Dag per card just to populate `CardProgram.image`.
    let m = ExchangeMemory::offline_for_cards(
        Arena::hbm(0x1001_6000_2000_0000, 4 << 20).unwrap().backing(),
        n_cards,
    )
    .unwrap();
    let empty_step = crate::packets::dag::ExchangeStepSpec::all_gather_uneven(
        vec![None; n_cards],
        vec![vec![None; n_cards]; n_cards],
    )
    .with_active_lanes(7);
    let plan = ExchangePlan::build(
        &modules,
        &[empty_step.clone(), empty_step],
        &vec![m.dummy_tx; n_cards],
        &vec![m.dummy_rx; n_cards],
        0,
    )
    .unwrap();
    let cmds = model::commands(n_cards).unwrap();

    let mut sequences = BTreeMap::new();
    for p in &topology.active_ports {
        sequences.insert((p.src_card, p.link.local_port), 1u32);
        let fp = fab.cards[p.src_card].ports.get_mut(&p.link.local_port).unwrap();
        fp.prog_ctrl.arm = 1;
        fp.prog_ctrl.issued = 1;
        fp.prog_ctrl.complete = 1;
        fp.expected_acks = expected_local_acks(steps);
    }

    let mut core = SessionCore::new(fab, topology.clone(), bindings);
    core.sequences = sequences;

    for &slot in slots_to_register {
        let mut cards = Vec::with_capacity(n_cards);
        for c in 0..n_cards {
            let nodes = vec![
                Node {
                    op: crate::packets::dag::Operation::ExternalSignal(plan.signal_op(c, 0).unwrap()),
                    after: vec![],
                },
                Node {
                    op: crate::packets::dag::Operation::ExternalWait(plan.wait_op(c, 0).unwrap()),
                    after: vec![0],
                },
                Node {
                    op: crate::packets::dag::Operation::ExternalSignal(plan.signal_op(c, 1).unwrap()),
                    after: vec![1],
                },
                Node {
                    op: crate::packets::dag::Operation::ExternalWait(plan.wait_op(c, 1).unwrap()),
                    after: vec![2],
                },
            ];
            let g = ExchangeGraph {
                plan: &plan,
                nodes,
                buffers: vec![m.hbm],
                reuse: vec![],
                kernels: vec![],
            };
            let dag = g.compile(c, m, cmds).unwrap();
            let boundary = ProgramBoundarySpans::from_dag_nodes(&g.nodes, &g.buffers, false).unwrap();
            cards.push(CardProgram {
                image: ExchangeImage::Fixed(Box::new(dag)),
                boundary,
                digest: plan.schedule_digest(),
            });
        }
        let mut ports = Vec::new();
        for p in &topology.active_ports {
            let hw = p.link.local_port;
            let entry = ProgDirEntry {
                prog_gen: 1,
                valid: 1,
                count: steps,
                hbm_lo: 0x5000_0000 + (slot as u32) * 0x8000,
                crc32: 0xabcd_0000 + slot as u32,
                mon_row: NET_MON_BASE + u32::from(hw),
                trig_sob_base: trig_base_for_lane(u32::from(p.sub_nic)).unwrap(),
                waiter_packed: 0,
            };
            core.fabric.as_mut().unwrap().cards[p.src_card]
                .ports
                .get_mut(&hw)
                .unwrap()
                .dir[slot] = entry;
            ports.push(PortProgram {
                port: PlanPort {
                    src_card: p.src_card,
                    dst_card: p.dst_card,
                    sub_nic: p.sub_nic,
                    link: p.link,
                    active_exchanges: steps,
                    expected_local_acks: expected_local_acks(steps),
                },
                entry,
                before: 0,
            });
        }
        core.slots[slot] = Some(Program {
            cards,
            ports,
            expected_triggers,
            dir_verified: false,
        });
    }
    core
}

#[test]
fn bar0_mmio_word_counts_2_4_8_cards_first_steady_and_after_local() {
    for n_cards in [2usize, 4, 8] {
        let n_ports = 3 * n_cards * (n_cards - 1);
        let bound_per_card = 3 * (n_cards - 1);
        let triggers_per_card = 3usize;
        let mut core = build_fake_core(n_cards, 8, &[0, 1]);

        let base_arm = baseline_634b350_arm_read_words(n_cards, n_ports);
        let base_submit = baseline_634b350_submit_read_words(n_cards, n_ports, triggers_per_card);

        // 1. First launch (full audit: all 48 monitors, all 64 SOBs, full 8-word dir,
        //    but targeted ProgCtrl readers + zero redundant pre-clear SOB reads).
        core.arm(0).unwrap();
        let arm_first = core.fabric.as_ref().unwrap().take_counts();
        core.submit_report().unwrap();
        let sub_first = core.fabric.as_ref().unwrap().take_counts();

        // Zero 32-word read_ctrl() or 16-word read_prog_ctrl() calls on happy path!
        assert_eq!(arm_first.ctrl_full_calls, 0);
        assert_eq!(arm_first.prog_ctrl_full_calls, 0);
        assert_eq!(sub_first.ctrl_full_calls, 0);
        assert_eq!(sub_first.prog_ctrl_full_calls, 0);

        let exp_arm_first = n_cards * (48 + 64) + n_ports * (5 + 8 + 2 + 2 + 1);
        assert_eq!(arm_first.total_read_words(), exp_arm_first, "n_cards={n_cards}");
        // During submit, 1 drain poll round fires 1 read_ctrl_status (2w) while queues publish
        // before retiring on the second round.
        let exp_sub_first_no_drain =
            n_ports * (2 + 4 + 2 + 2 + 3 + 8 + 1)
                + n_cards * (48 + 64 + bound_per_card + triggers_per_card);
        assert_eq!(
            sub_first.total_read_words() - 2,
            exp_sub_first_no_drain,
            "n_cards={n_cards} sub_first={sub_first:?}"
        );
        assert!(arm_first.total_read_words() < base_arm);
        assert!(sub_first.total_read_words() < base_submit);

        // 2. Second launch of slot 0 (steady-state clean: bound port monitors, bound ACKs +
        //    all 9 triggers + all NET_ARR_OFFSET..NET_SOB_COUNT, 2-word dir header).
        core.arm(0).unwrap();
        let arm_steady = core.fabric.as_ref().unwrap().take_counts();
        core.submit_report().unwrap();
        let sub_steady = core.fabric.as_ref().unwrap().take_counts();

        assert_eq!(arm_steady.audit_pool_monitors_calls, 0);
        assert_eq!(arm_steady.prog_dir_entry_calls, 0);
        assert_eq!(arm_steady.prog_dir_header_calls, n_ports);
        assert_eq!(sub_steady.audit_pool_monitors_calls, 0);
        assert_eq!(sub_steady.ctrl_full_calls, 0);
        assert_eq!(sub_steady.prog_ctrl_full_calls, 0);

        // Steady-state SOB reads per card = bound_per_card (ACKs) + (64 - 24) (triggers + arr + upper).
        let steady_sobs_per_card = bound_per_card + (NET_SOB_COUNT - NET_TRIG_OFFSET) as usize;
        let exp_arm_steady =
            n_cards * (bound_per_card + steady_sobs_per_card) + n_ports * (5 + 2 + 2 + 2 + 1);
        let exp_sub_steady_no_drain = n_ports * (2 + 4 + 2 + 2 + 3 + 8 + 1)
            + n_cards * (bound_per_card + steady_sobs_per_card + bound_per_card + triggers_per_card);
        assert_eq!(arm_steady.total_read_words(), exp_arm_steady, "n_cards={n_cards}");
        assert_eq!(
            sub_steady.total_read_words() - 2,
            exp_sub_steady_no_drain,
            "n_cards={n_cards}"
        );
        // Verify >65% BAR0 word-read reduction on steady-state runs across 2, 4, and 8 cards!
        let base_total = base_arm + base_submit;
        let steady_total = exp_arm_steady + exp_sub_steady_no_drain;
        assert!(
            steady_total * 100 <= base_total * 34,
            "n_cards={n_cards}: steady={steady_total} baseline={base_total}"
        );

        // 3. First launch of slot 1 while steady_clean == true still does full 8-word dir check.
        core.arm(1).unwrap();
        let arm_slot1 = core.fabric.as_ref().unwrap().take_counts();
        core.submit_report().unwrap();
        let _ = core.fabric.as_ref().unwrap().take_counts();
        assert_eq!(arm_slot1.prog_dir_entry_calls, n_ports);
        assert_eq!(arm_slot1.prog_dir_header_calls, 0);

        // Second launch of slot 1 uses 2-word dir header.
        core.arm(1).unwrap();
        let arm_slot1_repeat = core.fabric.as_ref().unwrap().take_counts();
        core.submit_report().unwrap();
        let _ = core.fabric.as_ref().unwrap().take_counts();
        assert_eq!(arm_slot1_repeat.prog_dir_entry_calls, 0);
        assert_eq!(arm_slot1_repeat.prog_dir_header_calls, n_ports);

        // 4. `run_local()` invalidates steady state -> forces full 48-mon + 64-SOB + 8-word dir!
        core.invalidate_steady_audit();
        core.arm(0).unwrap();
        let arm_after_local = core.fabric.as_ref().unwrap().take_counts();
        core.submit_report().unwrap();
        let sub_after_local = core.fabric.as_ref().unwrap().take_counts();
        assert_eq!(arm_after_local.total_read_words(), exp_arm_first);
        assert_eq!(sub_after_local.total_read_words() - 2, exp_sub_first_no_drain);
        assert_eq!(arm_after_local.audit_pool_monitors_calls, n_cards);
        assert_eq!(arm_after_local.prog_dir_entry_calls, n_ports);
        assert_eq!(sub_after_local.audit_pool_monitors_calls, n_cards);
    }
}

#[test]
fn exchange_run_report_populates_phases_stats_and_optional_device_spans() {
    let mut core = build_fake_core(2, 8, &[0]);
    assert!(core.last_report.is_none());

    // Default: device span timestamps disabled -> None.
    core.arm(0).unwrap();
    let r0 = core.submit_report().unwrap();
    assert_eq!(r0.queue_stats.len(), 2);
    assert_eq!(r0.queue_stats, core.queue_stats);
    assert_eq!(r0.device_span_ticks, None);
    assert_eq!(r0.device_entry_exit_ticks, None);
    assert!(r0.total >= r0.pre_submit_check + r0.submit_to_drain + r0.post_audit + r0.clear_counters);
    assert_eq!(core.last_report.as_ref(), Some(&r0));
    let line = r0.format_host_line();
    for key in ["arm_us=", "pre_us=", "drain_us=", "post_us=", "clear_us=", "total_us="] {
        assert!(line.contains(key), "missing {key} in {line}");
    }

    // Opt-in device span timestamps enabled -> populated per card in module order.
    core.device_span_timestamps = true;
    core.arm(0).unwrap();
    let r1 = core.submit_report().unwrap();
    assert_eq!(r1.device_span_ticks, Some(vec![500, 525]));
    assert_eq!(
        r1.device_entry_exit_ticks,
        Some(vec![(10_000, 10_500), (10_100, 10_625)])
    );
    assert_eq!(core.last_report.as_ref(), Some(&r1));
}

#[test]
fn fail_closed_pre_arm_and_post_drain_audits_abort_cleanly() {
    // Helper: run one clean pass so steady_clean == true, then run closure to inject fault.
    let run_steady = |inject: fn(&mut SessionCore<CountingFakeFabric>)| -> SessionCore<CountingFakeFabric> {
        let mut core = build_fake_core(2, 8, &[0]);
        core.arm(0).unwrap();
        core.submit_report().unwrap();
        assert!(core.steady_clean);
        inject(&mut core);
        core
    };

    // 1. Steady-state pre-arm catches residual arrival banks (33, 34) AND upper SOBs (35, 63),
    //    residual triggers (24..33), residual active local ACK, and armed active monitor.
    let first_hw = build_fake_core(2, 8, &[0]).bound_ports[0][0];
    for sob_idx in [u32::from(first_hw), NET_TRIG_OFFSET, NET_TRIG_OFFSET + 8, NET_ARR_OFFSET, NET_ARR_OFFSET + 1, 35, NET_SOB_COUNT - 1] {
        let mut core = run_steady(|_| {});
        core.fabric.as_mut().unwrap().cards[1].sobs[sob_idx as usize] = 1;
        let err = core.arm(0).unwrap_err();
        assert!(err.to_string().contains("residual network counter"), "sob {sob_idx}: {err}");
        assert!(core.failed.is_some() && core.fabric.as_ref().unwrap().qps_destroyed);
    }
    {
        let mut core = run_steady(|_| {});
        let hw = core.bound_ports[0][0];
        core.fabric.as_mut().unwrap().cards[0].mon_status[usize::from(hw)] = 0x3fd;
        let err = core.arm(0).unwrap_err();
        assert!(err.to_string().contains("monitor not idle"), "{err}");
        assert!(core.failed.is_some() && core.fabric.as_ref().unwrap().qps_destroyed);
    }

    // 2. First launch AND post-run_local catch inactive/unbound port SOB AND aux monitor (row 30)
    //    AND non-header ProgDirEntry corruption (crc32).
    for after_local in [false, true] {
        let prep = |core: &mut SessionCore<CountingFakeFabric>| {
            if after_local {
                core.arm(0).unwrap();
                core.submit_report().unwrap();
                core.invalidate_steady_audit();
            }
        };
        // Inactive aux monitor 30 armed.
        let mut core = build_fake_core(2, 8, &[0]);
        prep(&mut core);
        core.fabric.as_mut().unwrap().cards[0].mon_status[30] = 0x1fd;
        assert!(core.arm(0).is_err() && core.failed.is_some());

        // Inactive unbound port SOB non-zero.
        let mut core = build_fake_core(2, 8, &[0]);
        prep(&mut core);
        let unbound = (0u8..24).find(|p| !core.bound_ports[0].contains(p)).unwrap();
        core.fabric.as_mut().unwrap().cards[0].sobs[usize::from(unbound)] = 1;
        assert!(core.arm(0).is_err() && core.failed.is_some());

        // Non-header directory field (`crc32`) mutated.
        let mut core = build_fake_core(2, 8, &[0]);
        prep(&mut core);
        let hw = core.bound_ports[0][0];
        core.fabric.as_mut().unwrap().cards[0].ports.get_mut(&hw).unwrap().dir[0].crc32 ^= 1;
        let err = core.arm(0).unwrap_err();
        assert!(err.to_string().contains("stale directory"), "{err}");
        assert!(core.failed.is_some());
    }

    // 3. Steady-state catches stale directory (`prog_gen` or `valid == 0`) and busy port.
    for case in 0..4 {
        let mut core = run_steady(|_| {});
        let hw = core.bound_ports[0][0];
        let p = core.fabric.as_mut().unwrap().cards[0].ports.get_mut(&hw).unwrap();
        match case {
            0 => p.dir[0].prog_gen += 1,
            1 => p.dir[0].valid = 0,
            2 => p.prog_ctrl.state = PROG_STATE_RUNNING,
            _ => p.prog_ctrl.complete = p.prog_ctrl.arm.wrapping_sub(1),
        }
        let err = core.arm(0).unwrap_err();
        assert!(err.to_string().contains("busy or stale directory"), "case {case}: {err}");
        assert!(core.failed.is_some());
    }

    // 4. First-arm fault aborts cleanly.
    {
        let mut core = run_steady(|c| {
            let hw = c.bound_ports[0][0];
            c.fabric.as_mut().unwrap().fault = InjectFault::FirstArmFault { card: 0, hw };
        });
        let err = core.arm(0).unwrap_err();
        assert!(err.to_string().contains("first arm failed"), "{err}");
        assert!(core.failed.is_some());
    }

    // 5. Pre-submit lost armed program (all 6 fields) aborts BEFORE any compute submission!
    for case in 0..6 {
        let mut core = run_steady(|_| {});
        core.arm(0).unwrap();
        let hw = core.bound_ports[1][0];
        let p = core.fabric.as_mut().unwrap().cards[1].ports.get_mut(&hw).unwrap();
        match case {
            0 => p.ctrl.fault = 9,
            1 => p.ctrl.state = n::FAULT,
            2 => p.prog_ctrl.state = PROG_STATE_IDLE,
            3 => p.prog_ctrl.issued ^= 1,
            4 => p.prog_ctrl.active_gen ^= 1,
            _ => p.prog_ctrl.active_prog = 9,
        }
        let err = core.submit_report().unwrap_err();
        assert!(err.to_string().contains("lost armed program"), "case {case}: {err}");
        assert_eq!(core.fabric.as_ref().unwrap().cards[0].cg_seq, 8); // unchanged from run 1!
        assert!(core.failed.is_some());
    }

    // 6. Mid-drain fault, dirty marker, wrong completed count, wrong pulses, ACK overshoot,
    //    post-drain residual arrival/upper SOB, bad trigger, and armed active monitor.
    let hw0 = build_fake_core(2, 8, &[0]).bound_ports[0][0];
    let fault_cases = [
        (InjectFault::MidDrainFault { card: 0, hw: hw0 }, "exchange fault"),
        (InjectFault::DirtyMarker { card: 0, hw: hw0, slot: 3 }, "completion mismatch"),
        (InjectFault::WrongCompletedCount { card: 0, hw: hw0 }, "completion mismatch"),
        (InjectFault::WrongPulses { card: 0, hw: hw0 }, "completion mismatch"),
        (InjectFault::AckOvershoot { card: 0, hw: hw0 }, "ACK mismatch"),
        (InjectFault::PostDrainResidualSob { card: 1, idx: NET_ARR_OFFSET }, "expected 0"),
        (InjectFault::PostDrainResidualSob { card: 1, idx: NET_ARR_OFFSET + 1 }, "expected 0"),
        (InjectFault::PostDrainResidualSob { card: 1, idx: 40 }, "expected 0"),
        (InjectFault::PostDrainBadTrigger { card: 0, idx: NET_TRIG_OFFSET + 1 }, "expected"),
        (InjectFault::PostDrainArmedMonitor { card: 0, hw: hw0 }, "monitor not idle"),
    ];
    for (fault, needle) in fault_cases {
        let mut core = run_steady(|_| {});
        core.fabric.as_mut().unwrap().fault = fault;
        if matches!(fault, InjectFault::MidDrainFault { .. }) {
            // Keep compute CGs in flight long enough for the 1-port/round
            // drain sampler to visit every active port.
            core.fabric.as_mut().unwrap().drain_rounds_before_retire = 12;
        }
        core.arm(0).unwrap();
        let err = core.submit_report().unwrap_err();
        assert!(err.to_string().contains(needle), "fault={fault:?}: {err}");
        assert!(core.failed.is_some() && core.fabric.as_ref().unwrap().qps_destroyed);
        assert!(!core.steady_clean);
    }
}
