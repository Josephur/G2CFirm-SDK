// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline multi-rank tests for [`RankConnectInfo`] and [`ParticipantCore`]
//! simulating independent per-rank processes exchanging serialized bytes over
//! IPC, staggered non-lockstep submissions, negative peer/corruption checks,
//! and Section 7.3 `Drained` / `NotDrained` teardown invariants.

use super::*;
use crate::packets::dag::ExchangeStepSpec;
use g2cf_proto::network::{
    prog::{
        PROG_OP_ABORT, PROG_OP_LAUNCH, PROG_OP_REGISTER, PROG_STATE_ABORTING, PROG_STATE_IDLE,
        PROG_STATE_RUNNING,
    },
    sm2::{
        NET_ARR_OFFSET, NET_MON_COUNT, NET_SOB_COUNT, NET_TRIG_OFFSET,
        expected_armed_mon_status_queue,
    },
    topology::HLS2_INTERNAL_MASK,
};
use std::sync::{Arc, Mutex};

// ---------- Virtual multi-rank wire fabric for offline per-rank simulation ----------

struct VirtualPort {
    ctrl: n::Ctrl,
    prog_ctrl: ProgCtrl,
    prog_cmd: ProgCmd,
    owner: n::Owner,
    lease: WtdLease,
    dir: [ProgDirEntry; 24],
    tables: BTreeMap<u32, Vec<WtdDesc>>,
    markers: [u32; 8],
    sub_nic: u8,
    dst_rank: usize,
    local_qpn: u32,
    remote_qpn: Option<u32>,
    connected: bool,
    active_step_idx: usize,
}

struct VirtualRankState {
    hbm_va: u64,
    hbm_bytes: u32,
    hbm_data: Vec<u8>,
    shared_va: u64,
    shared_bytes: u64,
    shared_tables: BTreeMap<u64, Vec<u8>>,
    sobs: [u32; NET_SOB_COUNT as usize],
    mon_status: [u32; NET_MON_COUNT as usize],
    ports: BTreeMap<u8, VirtualPort>,
    qps_destroyed: bool,
    destroy_order_log: Vec<&'static str>,
    fail_nic_disarm: bool,
    undrainable_compute: bool,
    inject_mid_drain_fault: Option<u8>,
    cg_seq: u64,
    cg_done: u64,
    /// Step-by-step execution state for this rank's active compute program.
    active_plan: Option<VirtualComputeRun>,
}

struct VirtualComputeRun {
    steps: Vec<VirtualComputeStep>,
    cursor: usize,
    wait_started: bool,
}

#[derive(Clone)]
struct VirtualComputeStep {
    active_lanes: u8,
    trig_banks: [u8; 3],
    arr_bank: u8,
    expected_arrivals: u32,
}

struct VirtualCluster {
    ranks: Vec<VirtualRankState>,
}

impl VirtualCluster {
    fn new(modules: &[u8], hbm_bytes: u32) -> Self {
        let n = modules.len();
        let scale = if n > 4 {
            ExchangeScale::QualifyFiveToEight
        } else {
            ExchangeScale::Standard
        };
        let topology = ExchangeSession::topology(modules, 30, scale).unwrap();
        let mut ranks = Vec::with_capacity(n);
        for r in 0..n {
            let hbm_va = 0x1001_6000_8000_0000 + (r as u64) * 0x1000_0000;
            let shared_va = 0x1001_6000_5000_0000;
            let mut ports = BTreeMap::new();
            for p in topology.active_ports_from(r) {
                let hw = p.link.local_port;
                let qpn = 100 + (r as u32) * 32 + (p.dst_card as u32) * 4 + u32::from(p.sub_nic);
                ports.insert(
                    hw,
                    VirtualPort {
                        ctrl: n::Ctrl {
                            magic: n::MAGIC,
                            abi: n::ABI,
                            caps: n::caps(n::NIC_UP) | CAP_WTD | CAP_WTD_PROG,
                            state: n::UNBOUND,
                            fault: 0,
                            arc: 45 + u32::from(hw),
                            rank: (HLS2_INTERNAL_MASK & ((1 << hw) - 1)).count_ones(),
                            engines: HLS2_INTERNAL_MASK.count_ones(),
                            role: n::NIC_UP,
                            heartbeat: 1,
                            ..n::Ctrl::default()
                        },
                        prog_ctrl: ProgCtrl {
                            state: PROG_STATE_IDLE,
                            active_prog: u32::MAX,
                            ..ProgCtrl::default()
                        },
                        prog_cmd: ProgCmd::default(),
                        owner: n::Owner::default(),
                        lease: WtdLease::default(),
                        dir: [ProgDirEntry::default(); 24],
                        tables: BTreeMap::new(),
                        markers: [0; 8],
                        sub_nic: p.sub_nic,
                        dst_rank: p.dst_card,
                        local_qpn: qpn,
                        remote_qpn: None,
                        connected: false,
                        active_step_idx: 0,
                    },
                );
            }
            ranks.push(VirtualRankState {
                hbm_va,
                hbm_bytes,
                hbm_data: vec![0u8; hbm_bytes as usize],
                shared_va,
                shared_bytes: scale.table_bytes(),
                shared_tables: BTreeMap::new(),
                sobs: [0; NET_SOB_COUNT as usize],
                mon_status: [0x200; NET_MON_COUNT as usize],
                ports,
                qps_destroyed: false,
                destroy_order_log: Vec::new(),
                fail_nic_disarm: false,
                undrainable_compute: false,
                inject_mid_drain_fault: None,
                cg_seq: 0,
                cg_done: 0,
                active_plan: None,
            });
        }
        Self { ranks }
    }

    /// Drive wire transfers for all armed NIC ports whose trigger SOB is set,
    /// and advance any rank's compute state machine whose arrival SOB reached target.
    fn step_fabric(&mut self) -> bool {
        let mut any_progress = false;
        for _ in 0..16 {
            let mut progressed = false;

            // 1. Advance compute steps on each rank.
            for rank in &mut self.ranks {
                let mut raised_trigs: Vec<(u8, u8)> = Vec::new();
                let mut finished = false;
                if let Some(run) = rank.active_plan.as_mut() {
                    if run.cursor < run.steps.len() {
                        let step = run.steps[run.cursor].clone();
                        if !run.wait_started {
                            // ExternalSignal(k): raise active lane trigger SOBs.
                            for lane in 0..3u8 {
                                if step.active_lanes & (1 << lane) != 0 {
                                    let bank = step.trig_banks[usize::from(lane)];
                                    raised_trigs.push((lane, bank));
                                }
                            }
                            run.wait_started = true;
                            progressed = true;
                        } else {
                            // ExternalWait(k): wait for arr[arr_bank] >= expected_arrivals.
                            let arr_idx = (NET_ARR_OFFSET + u32::from(step.arr_bank)) as usize;
                            if rank.sobs[arr_idx] >= step.expected_arrivals {
                                rank.sobs[arr_idx] -= step.expected_arrivals;
                                // Clear previous exchange's trigger banks (mirroring MME CP0).
                                if run.cursor >= 1 {
                                    let prev = &run.steps[run.cursor - 1];
                                    for lane in 0..3u8 {
                                        if prev.active_lanes & (1 << lane) != 0 {
                                            let t_idx = (NET_TRIG_OFFSET
                                                + 3 * u32::from(lane)
                                                + u32::from(prev.trig_banks[usize::from(lane)]))
                                                as usize;
                                            rank.sobs[t_idx] = 0;
                                        }
                                    }
                                }
                                run.cursor += 1;
                                run.wait_started = false;
                                progressed = true;
                                if run.cursor == run.steps.len() {
                                    finished = true;
                                }
                            }
                        }
                    }
                }
                for (lane, bank) in raised_trigs {
                    let t_idx = (NET_TRIG_OFFSET + 3 * u32::from(lane) + u32::from(bank)) as usize;
                    rank.sobs[t_idx] += 1;
                }
                if finished {
                    rank.active_plan = None;
                    rank.cg_done = rank.cg_seq;
                }
            }

            // 2. Advance armed NIC ports whose trigger SOB reached target.
            let mut transfers: Vec<(usize, u8, usize, WtdDesc)> = Vec::new();
            for (r, rank_state) in self.ranks.iter().enumerate() {
                if rank_state.qps_destroyed {
                    continue;
                }
                let hw_list: Vec<u8> = rank_state.ports.keys().copied().collect();
                for hw in hw_list {
                    let (running, _slot, step_idx, sub_nic, dst_rank, hbm_lo) = {
                        let p = &rank_state.ports[&hw];
                        if p.prog_ctrl.state != PROG_STATE_RUNNING || !p.connected {
                            continue;
                        }
                        let slot = p.prog_ctrl.active_prog as usize;
                        (
                            true,
                            slot,
                            p.active_step_idx,
                            p.sub_nic,
                            p.dst_rank,
                            p.dir[slot].hbm_lo,
                        )
                    };
                    if !running {
                        continue;
                    }
                    let desc = {
                        let p = &rank_state.ports[&hw];
                        let table = &p.tables[&hbm_lo];
                        if step_idx >= table.len() {
                            continue;
                        }
                        table[step_idx]
                    };
                    let trig_idx = (NET_TRIG_OFFSET + 3 * u32::from(sub_nic) + desc.trig_bank) as usize;
                    if rank_state.sobs[trig_idx] >= desc.trig_target {
                        transfers.push((r, hw, dst_rank, desc));
                    }
                }
            }
            for (src_r, hw, dst_r, desc) in transfers {
                progressed = true;
                // Copy payload bytes from src HBM to dst HBM (RDMA WRITE).
                let src_addr = u64::from(desc.local_lo) | (u64::from(desc.local_hi) << 32);
                let dst_addr = u64::from(desc.remote_lo) | (u64::from(desc.remote_hi) << 32);
                let src_off = (src_addr - self.ranks[src_r].hbm_va) as usize;
                let dst_off = (dst_addr - self.ranks[dst_r].hbm_va) as usize;
                let len = desc.bytes as usize;
                let payload = self.ranks[src_r].hbm_data[src_off..src_off + len].to_vec();
                self.ranks[dst_r].hbm_data[dst_off..dst_off + len].copy_from_slice(&payload);

                // Remote SOB increment on dst card.
                if desc.flags & WTD_FLAG_REMOTE_SOB != 0 {
                    let arr_idx = if desc.remote_sob_lbw == PROG_ARR0_LBW {
                        NET_ARR_OFFSET as usize
                    } else {
                        (NET_ARR_OFFSET + 1) as usize
                    };
                    self.ranks[dst_r].sobs[arr_idx] += desc.remote_sob_data & 0x7fff;
                }
                // Local ACK SOB increment on src card.
                if desc.flags & WTD_FLAG_LOCAL_SOB != 0 {
                    self.ranks[src_r].sobs[usize::from(hw)] += 1;
                }
                // Advance port state / re-arm next bank or complete program.
                let (next_mon, finished) = {
                    let p = self.ranks[src_r].ports.get_mut(&hw).unwrap();
                    p.active_step_idx += 1;
                    p.prog_ctrl.completed_exchanges += 1;
                    let pulses = p.prog_ctrl.pulses() + 1;
                    p.prog_ctrl.pulses_lo = pulses as u32;
                    p.prog_ctrl.pulses_hi = (pulses >> 32) as u32;
                    let slot = p.prog_ctrl.active_prog as usize;
                    let total = p.dir[slot].count as usize;
                    if p.active_step_idx >= total {
                        p.prog_ctrl.state = PROG_STATE_IDLE;
                        p.prog_ctrl.complete = p.prog_ctrl.issued;
                        (0x200u32, true)
                    } else {
                        let next_desc = p.tables[&p.dir[slot].hbm_lo][p.active_step_idx];
                        let watched = NET_SOB_BASE
                            + NET_TRIG_OFFSET
                            + 3 * u32::from(p.sub_nic)
                            + next_desc.trig_bank;
                        (expected_armed_mon_status_queue(watched), false)
                    }
                };
                self.ranks[src_r].mon_status[usize::from(hw)] = next_mon;
                let _ = finished;
            }
            if !progressed {
                break;
            }
            any_progress = true;
        }
        any_progress
    }
}

struct VirtualRankFabric {
    cluster: Arc<Mutex<VirtualCluster>>,
    rank: usize,
    /// Per-slot parsed compute steps for virtual execution.
    slot_steps: Vec<VirtualComputeStep>,
}

struct VirtualQueue {
    pending: bool,
    target: u64,
    steps: Vec<VirtualComputeStep>,
    stats: ExchangeQueueStats,
}

impl VirtualRankFabric {
    fn new(cluster: Arc<Mutex<VirtualCluster>>, rank: usize) -> Self {
        Self {
            cluster,
            rank,
            slot_steps: Vec::new(),
        }
    }

    fn connect_info(&self, modules: &[u8], compact: bool, wide: bool) -> RankConnectInfo {
        let scale = if modules.len() > 4 {
            ExchangeScale::QualifyFiveToEight
        } else {
            ExchangeScale::Standard
        };
        let guard = self.cluster.lock().unwrap();
        let st = &guard.ranks[self.rank];
        let mut qpns = [[0u32; 3]; HLS2_MODULES];
        for p in st.ports.values() {
            qpns[p.dst_rank][usize::from(p.sub_nic)] = p.local_qpn;
        }
        let sram = Arena::sram(SRAM_BYTES - SCAL_BARRIER_BYTES).unwrap().backing();
        RankConnectInfo::new(
            modules,
            self.rank,
            compact,
            wide,
            scale,
            st.hbm_va,
            st.hbm_bytes,
            sram.address() as u32,
            sram.bytes() as u32,
            DEFAULT_WQ_SIZE,
            qpns,
        )
        .unwrap()
    }
}

fn decode_descs(raw: &[u8]) -> Result<Vec<WtdDesc>> {
    if !raw.len().is_multiple_of(64) {
        return Err("descriptor table length not a multiple of 64".into());
    }
    let mut out = Vec::with_capacity(raw.len() / 64);
    for chunk in raw.chunks_exact(64) {
        let w = |i: usize| u32::from_le_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
        out.push(WtdDesc {
            flags: w(0),
            bytes: w(1),
            local_lo: w(2),
            local_hi: w(3),
            remote_lo: w(4),
            remote_hi: w(5),
            remote_sob_lbw: w(6),
            remote_sob_data: w(7),
            trig_bank: w(8),
            trig_target: w(9),
            tag: w(10),
            reduction: w(11),
            exchange_idx: w(12),
            reserved: [w(13), w(14), w(15)],
        });
    }
    Ok(out)
}

impl ParticipantFabric for VirtualRankFabric {
    type Queue = VirtualQueue;
    type Baseline = ();
    type SpanState = (u64, (u32, u32));

    fn hbm_va(&self) -> u64 {
        self.cluster.lock().unwrap().ranks[self.rank].hbm_va
    }
    fn hbm_bytes(&self) -> u32 {
        self.cluster.lock().unwrap().ranks[self.rank].hbm_bytes
    }
    fn shared_device_va(&self) -> u64 {
        self.cluster.lock().unwrap().ranks[self.rank].shared_va
    }
    fn shared_core_addr(&self) -> u32 {
        self.cluster.lock().unwrap().ranks[self.rank].shared_va as u32
    }
    fn shared_bytes(&self) -> u64 {
        self.cluster.lock().unwrap().ranks[self.rank].shared_bytes
    }
    fn sram_pool(&self) -> (u32, u32) {
        let sram = Arena::sram(SRAM_BYTES - SCAL_BARRIER_BYTES).unwrap().backing();
        (sram.address() as u32, sram.bytes() as u32)
    }
    fn local_qpn(&self, dst: usize, sub: u8) -> Result<u32> {
        let guard = self.cluster.lock().unwrap();
        guard.ranks[self.rank]
            .ports
            .values()
            .find(|p| p.dst_rank == dst && p.sub_nic == sub)
            .map(|p| p.local_qpn)
            .ok_or_else(|| format!("missing virtual QP for {dst} sub {sub}").into())
    }
    fn connect_peers(
        &mut self,
        _topology: &ProgExchangePlan,
        rank: usize,
        peers: &[RankConnectInfo],
    ) -> Result<()> {
        let mut guard = self.cluster.lock().unwrap();
        for p in guard.ranks[self.rank].ports.values_mut() {
            let remote_qpn = peers[p.dst_rank].qpn_for(rank, p.sub_nic)?;
            p.remote_qpn = Some(remote_qpn);
            p.connected = true;
        }
        Ok(())
    }

    fn read_ctrl(&self, hw_port: u8) -> Result<n::Ctrl> {
        let mut guard = self.cluster.lock().unwrap();
        let p = guard.ranks[self.rank].ports.get_mut(&hw_port).unwrap();
        p.ctrl.heartbeat = p.ctrl.heartbeat.wrapping_add(1);
        Ok(p.ctrl)
    }
    fn read_ctrl_status(&self, hw_port: u8) -> Result<(u32, u32)> {
        let guard = self.cluster.lock().unwrap();
        let c = &guard.ranks[self.rank].ports[&hw_port].ctrl;
        Ok((c.state, c.fault))
    }
    fn read_prog_ctrl(&self, hw_port: u8) -> Result<ProgCtrl> {
        Ok(self.cluster.lock().unwrap().ranks[self.rank].ports[&hw_port].prog_ctrl)
    }
    fn read_prog_idle_snapshot(&self, hw_port: u8) -> Result<(u32, u32, u32, u64)> {
        let guard = self.cluster.lock().unwrap();
        let pc = &guard.ranks[self.rank].ports[&hw_port].prog_ctrl;
        Ok((pc.arm, pc.complete, pc.state, pc.pulses()))
    }
    fn read_prog_run_status(&self, hw_port: u8) -> Result<(u32, u32)> {
        let guard = self.cluster.lock().unwrap();
        let pc = &guard.ranks[self.rank].ports[&hw_port].prog_ctrl;
        Ok((pc.issued, pc.state))
    }
    fn read_prog_armed_status(&self, hw_port: u8) -> Result<(u32, u32, u32, u32)> {
        let guard = self.cluster.lock().unwrap();
        let pc = &guard.ranks[self.rank].ports[&hw_port].prog_ctrl;
        Ok((pc.issued, pc.active_prog, pc.active_gen, pc.state))
    }
    fn read_prog_done_status(&self, hw_port: u8) -> Result<(u32, u32)> {
        let guard = self.cluster.lock().unwrap();
        let pc = &guard.ranks[self.rank].ports[&hw_port].prog_ctrl;
        Ok((pc.complete, pc.state))
    }
    fn read_prog_completion_counts(&self, hw_port: u8) -> Result<(u32, u64)> {
        let guard = self.cluster.lock().unwrap();
        let pc = &guard.ranks[self.rank].ports[&hw_port].prog_ctrl;
        Ok((pc.completed_exchanges, pc.pulses()))
    }
    fn read_prog_dir_entry(&self, hw_port: u8, prog_id: u32) -> Result<ProgDirEntry> {
        Ok(self.cluster.lock().unwrap().ranks[self.rank].ports[&hw_port].dir[prog_id as usize])
    }
    fn read_prog_dir_header(&self, hw_port: u8, prog_id: u32) -> Result<(u32, u32)> {
        let guard = self.cluster.lock().unwrap();
        let d = &guard.ranks[self.rank].ports[&hw_port].dir[prog_id as usize];
        Ok((d.prog_gen, d.valid))
    }
    fn read_prog_markers(&self, hw_port: u8) -> Result<[u32; 8]> {
        Ok(self.cluster.lock().unwrap().ranks[self.rank].ports[&hw_port].markers)
    }
    fn write_owner(&mut self, hw_port: u8, owner: n::Owner) -> Result<()> {
        self.cluster.lock().unwrap().ranks[self.rank]
            .ports
            .get_mut(&hw_port)
            .unwrap()
            .owner = owner;
        Ok(())
    }
    fn write_wtd_lease(&mut self, hw_port: u8, lease: WtdLease) -> Result<()> {
        self.cluster.lock().unwrap().ranks[self.rank]
            .ports
            .get_mut(&hw_port)
            .unwrap()
            .lease = lease;
        Ok(())
    }
    fn write_mode(&mut self, _hw_port: u8, _mode: u32) -> Result<()> {
        Ok(())
    }
    fn publish_bind(&mut self, hw_port: u8, _cookie: u32) -> Result<()> {
        let mut guard = self.cluster.lock().unwrap();
        let st = &mut guard.ranks[self.rank];
        let p = st.ports.get_mut(&hw_port).unwrap();
        p.ctrl.state = n::READY;
        st.sobs[usize::from(hw_port)] = 1; // WTD_PROBE self-ACK
        Ok(())
    }
    fn write_prog_cmd(&mut self, hw_port: u8, cmd: ProgCmd) -> Result<()> {
        self.cluster.lock().unwrap().ranks[self.rank]
            .ports
            .get_mut(&hw_port)
            .unwrap()
            .prog_cmd = cmd;
        Ok(())
    }
    fn publish_prog_arm(&mut self, hw_port: u8, seq: u32) -> Result<()> {
        let mut guard = self.cluster.lock().unwrap();
        let st = &mut guard.ranks[self.rank];
        let cmd = st.ports[&hw_port].prog_cmd;
        let sub_nic = st.ports[&hw_port].sub_nic;
        match cmd.op {
            PROG_OP_REGISTER => {
                let off = u64::from(cmd.hbm_lo - st.shared_va as u32);
                let raw = st.shared_tables.get(&off).ok_or("missing uploaded table")?.clone();
                let descs = decode_descs(&raw)?;
                assert_eq!(descs.len(), cmd.count as usize);
                let p = st.ports.get_mut(&hw_port).unwrap();
                p.prog_ctrl.arm = seq;
                p.prog_ctrl.issued = seq;
                p.prog_ctrl.complete = seq;
                let reg_gen = next_seq(p.prog_ctrl.last_reg_gen);
                p.prog_ctrl.last_reg_gen = reg_gen;
                p.dir[cmd.prog_id as usize] = ProgDirEntry {
                    prog_gen: reg_gen,
                    valid: 1,
                    count: cmd.count,
                    hbm_lo: cmd.hbm_lo,
                    crc32: cmd.crc32,
                    mon_row: cmd.mon_row,
                    trig_sob_base: cmd.trig_sob_base,
                    waiter_packed: cmd.waiter_packed,
                };
                p.tables.insert(cmd.hbm_lo, descs);
            }
            PROG_OP_LAUNCH => {
                let p = st.ports.get_mut(&hw_port).unwrap();
                p.prog_ctrl.arm = seq;
                let slot = cmd.prog_id as usize;
                let ent = p.dir[slot];
                if ent.valid != 1 || ent.prog_gen != cmd.prog_gen {
                    p.ctrl.state = n::FAULT;
                    p.ctrl.fault = 2;
                } else {
                    p.prog_ctrl.issued = seq;
                    p.prog_ctrl.active_prog = cmd.prog_id;
                    p.prog_ctrl.active_gen = cmd.prog_gen;
                    p.prog_ctrl.completed_exchanges = 0;
                    p.prog_ctrl.state = PROG_STATE_RUNNING;
                    p.active_step_idx = 0;
                    let watched = NET_SOB_BASE + NET_TRIG_OFFSET + 3 * u32::from(sub_nic);
                    st.mon_status[usize::from(hw_port)] = expected_armed_mon_status_queue(watched);
                }
            }
            PROG_OP_ABORT => {
                let p = st.ports.get_mut(&hw_port).unwrap();
                p.prog_ctrl.arm = seq;
                p.prog_ctrl.issued = seq;
                p.prog_ctrl.state = PROG_STATE_ABORTING;
                p.prog_ctrl.state = PROG_STATE_IDLE;
                p.prog_ctrl.complete = seq;
            }
            _ => {}
        }
        Ok(())
    }

    fn read_sob(&self, idx: u32) -> Result<u32> {
        Ok(self.cluster.lock().unwrap().ranks[self.rank].sobs[idx as usize])
    }
    fn write_sob(&mut self, idx: u32, raw_val: u32) -> Result<()> {
        self.cluster.lock().unwrap().ranks[self.rank].sobs[idx as usize] = raw_val & SOB_MAX_VAL;
        Ok(())
    }
    fn clear_sob(&mut self, idx: u32) -> Result<()> {
        self.cluster.lock().unwrap().ranks[self.rank].sobs[idx as usize] = 0;
        Ok(())
    }
    fn clear_all_sobs(&mut self) -> Result<()> {
        let mut guard = self.cluster.lock().unwrap();
        let st = &mut guard.ranks[self.rank];
        st.destroy_order_log.push("clear_all_sobs");
        st.sobs.fill(0);
        Ok(())
    }
    fn read_mon_status(&self, mon_idx: u32) -> Result<u32> {
        Ok(self.cluster.lock().unwrap().ranks[self.rank].mon_status[mon_idx as usize])
    }
    fn configure_monitor_unarmed(&mut self, cfg: MonitorArmConfig) -> Result<u32> {
        self.cluster.lock().unwrap().ranks[self.rank].mon_status[cfg.mon_idx as usize] = 0x200;
        Ok(0)
    }
    fn retire_nic_monitors_only(&mut self) -> Result<usize> {
        let mut guard = self.cluster.lock().unwrap();
        let st = &mut guard.ranks[self.rank];
        st.destroy_order_log.push("retire_nic_monitors_only");
        if st.fail_nic_disarm {
            return Err("injected NIC monitor disarm failure".into());
        }
        st.mon_status[..24].fill(0x200);
        Ok(0)
    }
    fn retire_armed_monitors(&mut self) -> Result<usize> {
        let mut guard = self.cluster.lock().unwrap();
        let st = &mut guard.ranks[self.rank];
        st.destroy_order_log.push("retire_armed_monitors");
        st.mon_status.fill(0x200);
        Ok(0)
    }
    fn audit_pool_monitors_idle(&self) -> Result<Vec<u32>> {
        let guard = self.cluster.lock().unwrap();
        let st = &guard.ranks[self.rank];
        for (i, &m) in st.mon_status.iter().enumerate() {
            if !g2cf_proto::network::sm2::is_mon_status_idle(m) {
                return Err(format!("rank {} monitor {i} not idle: {m:#x}", self.rank).into());
            }
        }
        Ok(st.mon_status.to_vec())
    }
    fn upload_internal(&mut self, dst_va: u64, data: &[u8]) -> Result<()> {
        let mut guard = self.cluster.lock().unwrap();
        let st = &mut guard.ranks[self.rank];
        let off = dst_va
            .checked_sub(st.shared_va)
            .ok_or("upload outside shared")?;
        st.shared_tables.insert(off, data.to_vec());
        Ok(())
    }

    fn prepare_compute(
        &mut self,
        _image: &ExchangeImage,
        span_timestamps: bool,
    ) -> Result<PreparedCompute<Self::Queue, Self::Baseline, Self::SpanState>> {
        let next_target = self.cluster.lock().unwrap().ranks[self.rank].cg_seq + 8;
        let queue = VirtualQueue {
            pending: true,
            target: next_target,
            steps: self.slot_steps.clone(),
            stats: ExchangeQueueStats {
                submissions: 1,
                empty_refills: 0,
                peak_credits: 8,
                peak_ring_bytes: 1024,
            },
        };
        let span = span_timestamps.then_some((
            400 + (self.rank as u64) * 20,
            (20_000 + (self.rank as u32) * 50, 20_400 + (self.rank as u32) * 70),
        ));
        Ok(PreparedCompute {
            queue,
            baseline: (),
            span,
        })
    }

    fn queue_pending(queue: &Self::Queue) -> bool {
        queue.pending
    }

    fn submit_compute(
        &mut self,
        queue: &mut Self::Queue,
        active: &mut Option<u64>,
    ) -> Result<bool> {
        if !queue.pending {
            return Ok(false);
        }
        queue.pending = false;
        let mut guard = self.cluster.lock().unwrap();
        let st = &mut guard.ranks[self.rank];
        st.cg_seq = queue.target;
        st.active_plan = Some(VirtualComputeRun {
            steps: queue.steps.clone(),
            cursor: 0,
            wait_started: false,
        });
        *active = Some(queue.target);
        guard.step_fabric();
        Ok(true)
    }

    fn wait_compute_cg(&mut self, target: u64, _timeout: Duration) -> Result<bool> {
        let mut guard = self.cluster.lock().unwrap();
        if let Some(hw) = guard.ranks[self.rank].inject_mid_drain_fault.take() {
            let p = guard.ranks[self.rank].ports.get_mut(&hw).unwrap();
            p.ctrl.state = n::FAULT;
            p.ctrl.fault = 11;
            return Ok(false);
        }
        guard.step_fabric();
        Ok(guard.ranks[self.rank].cg_done >= target)
    }

    fn drain_compute_cg(&mut self, target: u64, _timeout: Duration) -> Result<bool> {
        let mut guard = self.cluster.lock().unwrap();
        let st = &mut guard.ranks[self.rank];
        st.destroy_order_log.push("drain_compute_cg");
        if st.undrainable_compute {
            return Ok(false);
        }
        st.active_plan = None;
        st.cg_done = target;
        Ok(true)
    }

    fn verify_compute(
        &mut self,
        _target: u64,
        _image: &ExchangeImage,
        _baseline: &Self::Baseline,
    ) -> Result<()> {
        Ok(())
    }

    fn clear_compute(&self, _image: &ExchangeImage) -> Result<()> {
        Ok(())
    }

    fn queue_stats(queue: &Self::Queue) -> ExchangeQueueStats {
        queue.stats
    }

    fn read_device_span(&mut self, state: Self::SpanState) -> Result<(u64, (u32, u32))> {
        Ok(state)
    }

    fn card_healthy(&self) -> bool {
        true
    }

    fn destroy_all_qps(&mut self) {
        let mut guard = self.cluster.lock().unwrap();
        let st = &mut guard.ranks[self.rank];
        st.destroy_order_log.push("destroy_all_qps");
        st.qps_destroyed = true;
    }

    fn qps_closed_cleanly(&self) -> bool {
        self.cluster.lock().unwrap().ranks[self.rank].qps_destroyed
    }

    fn check_async_errors(&self) -> Result<()> {
        Ok(())
    }

    fn check_stop(&self) -> Result<()> {
        Ok(())
    }

    fn poll_progress(&mut self) -> Result<()> {
        let progressed = self.cluster.lock().unwrap().step_fabric();
        if !progressed {
            std::thread::sleep(Duration::from_micros(50));
        }
        Ok(())
    }

    fn teardown_quiet(&self) -> Duration {
        Duration::from_millis(1)
    }
}

type VirtualParticipants = (
    Arc<Mutex<VirtualCluster>>,
    Vec<ParticipantCore<VirtualRankFabric>>,
    Vec<[u8; RANK_CONNECT_INFO_BYTES]>,
);

fn build_virtual_participants(
    modules: &[u8],
    hbm_bytes: u32,
    compact: bool,
    wide: bool,
) -> VirtualParticipants {
    let n = modules.len();
    let scale = if n > 4 {
        ExchangeScale::QualifyFiveToEight
    } else {
        ExchangeScale::Standard
    };
    let topology = ExchangeSession::topology(modules, 30, scale).unwrap();
    let cluster = Arc::new(Mutex::new(VirtualCluster::new(modules, hbm_bytes)));
    let mut cores = Vec::with_capacity(n);
    let mut wire_bytes = Vec::with_capacity(n);
    for r in 0..n {
        let fab = VirtualRankFabric::new(cluster.clone(), r);
        let info = fab.connect_info(modules, compact, wide);
        let memory = info.memory().unwrap();
        wire_bytes.push(info.to_bytes());
        cores.push(ParticipantCore::new(fab, topology.clone(), r, info, memory));
    }
    (cluster, cores, wire_bytes)
}

fn register_virtual_plan(
    core: &mut ParticipantCore<VirtualRankFabric>,
    slot: u8,
    plan: &ExchangePlan,
) -> Result<()> {
    let r = core.rank;
    let m = core.memory;
    let mut nodes = Vec::new();
    for k in 0..plan.total_exchange_count() {
        let prev = nodes.len().checked_sub(1);
        let sig_idx = nodes.len();
        nodes.push(Node {
            op: crate::packets::dag::Operation::ExternalSignal(plan.signal_op(r, k)?),
            after: prev.into_iter().collect(),
        });
        nodes.push(Node {
            op: crate::packets::dag::Operation::ExternalWait(plan.wait_op(r, k)?),
            after: vec![sig_idx],
        });
    }
    let g = ExchangeGraph {
        plan,
        nodes,
        buffers: vec![m.hbm],
        reuse: vec![],
        kernels: vec![],
    };
    let steps: Vec<VirtualComputeStep> = plan
        .steps()
        .iter()
        .map(|s| VirtualComputeStep {
            active_lanes: s.active_lanes,
            trig_banks: s.trig_banks,
            arr_bank: s.arr_bank,
            expected_arrivals: u32::from(s.expected_arrivals),
        })
        .collect();
    let cmds = model::commands(plan.card_count())?;
    core.register_with(slot, &g, ExchangeLayout::Plain, |fab, graph, _layout| {
        fab.slot_steps = steps;
        let dag = graph.compile(r, m, cmds)?;
        Ok(ExchangeImage::Fixed(Box::new(dag)))
    })
}

fn re_crc(bytes: &mut [u8; RANK_CONNECT_INFO_BYTES]) {
    let crc = crc32c_bytes(&bytes[..156]);
    bytes[156..160].copy_from_slice(&crc.to_le_bytes());
}

#[test]
fn rank_connect_info_roundtrip_and_corruption_refusals() -> Result<()> {
    for (modules, compact, wide) in [
        (&[0u8, 1][..], false, false),
        (&[0u8, 2, 5, 7][..], true, true),
        (&[0u8, 1, 2, 3, 4, 5, 6, 7][..], true, true),
    ] {
        let (_, _, wire_blobs) = build_virtual_participants(modules, 4 << 20, compact, wide);
        for (r, blob) in wire_blobs.iter().enumerate() {
            let parsed = RankConnectInfo::from_bytes(blob)?;
            assert_eq!(parsed.rank(), r);
            assert_eq!(parsed.card_count(), modules.len());
            assert_eq!(parsed.module_id(), modules[r]);
            assert_eq!(parsed.modules(), modules);
            assert_eq!(parsed.is_compact(), compact);
            assert_eq!(parsed.is_wide(), wide);
            assert_eq!(
                parsed.scale(),
                if modules.len() > 4 {
                    ExchangeScale::QualifyFiveToEight
                } else {
                    ExchangeScale::Standard
                }
            );
            assert_eq!(parsed.wq_size(), DEFAULT_WQ_SIZE);
            assert_eq!(parsed.to_bytes(), *blob);
            let mem = parsed.memory()?;
            assert_eq!(mem.hbm.address(), parsed.hbm_va() + PREFIX);
            for peer in 0..modules.len() {
                if peer == r {
                    assert!(parsed.qpn_for(peer, 0).is_err());
                } else {
                    for sub in 0..3u8 {
                        assert!((1..=65535).contains(&parsed.qpn_for(peer, sub)?));
                    }
                    assert!(parsed.qpn_for(peer, 3).is_err());
                }
            }
        }
    }

    // Negative serialization/validation tests.
    let (_, _, wire_blobs) = build_virtual_participants(&[0, 1, 2, 3], 4 << 20, true, false);
    let good = wire_blobs[1];

    // Wrong lengths.
    assert!(RankConnectInfo::from_bytes(&good[..159]).is_err());
    assert!(RankConnectInfo::from_bytes(&[good.as_slice(), &[0]].concat()).is_err());

    // Single-bit flip in EVERY byte position caught by CRC-32C.
    for pos in 0..RANK_CONNECT_INFO_BYTES {
        let mut flipped = good;
        flipped[pos] ^= 1;
        assert!(
            RankConnectInfo::from_bytes(&flipped).is_err(),
            "bit flip at byte {pos} must fail"
        );
    }

    // Re-CRC'd semantic violations must all fail closed.
    type InfoMutator = fn(&mut [u8; RANK_CONNECT_INFO_BYTES]);
    let bad_cases: [(&str, InfoMutator); 19] = [
        ("bad_magic", |b| b[0] ^= 0xff),
        ("bad_version", |b| b[4..6].copy_from_slice(&2u16.to_le_bytes())),
        ("unknown_flags", |b| b[6..8].copy_from_slice(&0x80u16.to_le_bytes())),
        ("bad_scale_flag", |b| b[6..8].copy_from_slice(&FLAG_QUALIFY_5_8.to_le_bytes())),
        ("bad_card_count_1", |b| b[9] = 1),
        ("bad_card_count_9", |b| b[9] = 9),
        ("rank_out_of_range", |b| b[8] = 4),
        ("module_mismatch", |b| b[10] = 0),
        ("reserved0_nonzero", |b| b[11] = 1),
        ("dup_module", |b| b[14] = b[12]),
        ("trailing_module_nonzero", |b| b[19] = 5),
        ("first_128mib_hbm", |b| {
            b[20..28].copy_from_slice(&0x1001_6000_0400_0000u64.to_le_bytes());
        }),
        ("hbm_too_small", |b| {
            b[28..32].copy_from_slice(&(PREFIX as u32).to_le_bytes());
        }),
        ("bad_sram", |b| {
            b[32..36].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        }),
        ("bad_wq_size", |b| {
            b[40..44].copy_from_slice(&128u32.to_le_bytes());
        }),
        ("zero_active_qpn", |b| {
            b[44..48].copy_from_slice(&0u32.to_le_bytes());
        }),
        ("nonzero_self_qpn", |b| {
            b[44 + 12..44 + 16].copy_from_slice(&77u32.to_le_bytes());
        }),
        ("nonzero_inactive_qpn", |b| {
            b[44 + 4 * 12..44 + 4 * 12 + 4].copy_from_slice(&88u32.to_le_bytes());
        }),
        ("reserved1_nonzero", |b| b[140] = 1),
    ];
    for (name, mutate) in bad_cases {
        let mut tampered = good;
        mutate(&mut tampered);
        re_crc(&mut tampered);
        assert!(
            RankConnectInfo::from_bytes(&tampered).is_err(),
            "tampered case '{name}' must fail"
        );
    }
    Ok(())
}

#[test]
fn validate_peer_set_accepts_full_or_remote_only_and_rejects_mismatches() -> Result<()> {
    let (_, _, wire_blobs) = build_virtual_participants(&[0, 2, 4, 6], 4 << 20, true, true);
    let infos: Vec<RankConnectInfo> = wire_blobs
        .iter()
        .map(|b| RankConnectInfo::from_bytes(b))
        .collect::<Result<_>>()?;

    // Reversed full set (with self) and remote-only set both yield canonical rank order.
    let mut rev = infos.clone();
    rev.reverse();
    assert_eq!(validate_peer_set(&infos[1], &rev)?, infos);
    let remote_only = [infos[3], infos[0], infos[2]];
    assert_eq!(validate_peer_set(&infos[1], &remote_only)?, infos);

    // Missing peer.
    assert!(validate_peer_set(&infos[1], &[infos[0], infos[2]]).is_err());
    // Duplicate peer.
    assert!(validate_peer_set(&infos[1], &[infos[0], infos[0], infos[2]]).is_err());
    // Duplicate self.
    assert!(validate_peer_set(&infos[1], &[infos[1], infos[1], infos[0], infos[2]]).is_err());
    // Tampered self record in peers slice.
    let mut bad_self = infos[1];
    bad_self.hbm_va += 4096;
    assert!(validate_peer_set(&infos[1], &[infos[0], bad_self, infos[2], infos[3]]).is_err());
    // Mismatched wide flag on peer.
    let (_, _, other_blobs) = build_virtual_participants(&[0, 2, 4, 6], 4 << 20, true, false);
    let mismatch_wide = RankConnectInfo::from_bytes(&other_blobs[2])?;
    assert!(validate_peer_set(&infos[1], &[infos[0], mismatch_wide, infos[3]]).is_err());
    // Mismatched modules on peer.
    let (_, _, mod_blobs) = build_virtual_participants(&[0, 2, 4, 7], 4 << 20, true, true);
    let mismatch_mod = RankConnectInfo::from_bytes(&mod_blobs[2])?;
    assert!(validate_peer_set(&infos[1], &[infos[0], mismatch_mod, infos[3]]).is_err());
    Ok(())
}

#[test]
fn multi_rank_participants_exchange_serialized_info_and_replay_2_4_8_cards() -> Result<()> {
    for modules in [&[0u8, 1][..], &[0u8, 1, 2, 3][..], &[0u8, 1, 2, 3, 4, 5, 6, 7][..]] {
        let n = modules.len();
        let (cluster, mut cores, wire_blobs) =
            build_virtual_participants(modules, 4 << 20, true, true);

        // Pre-connect operations fail closed.
        assert!(cores[0].arm(0).is_err());

        // Each rank independently deserializes peer bytes and connects.
        for core in &mut cores {
            let peers: Vec<RankConnectInfo> = wire_blobs
                .iter()
                .map(|b| RankConnectInfo::from_bytes(b))
                .collect::<Result<_>>()?;
            core.connect(&peers, Duration::from_secs(5))?;
            assert!(core.connected);
            // Calling connect() a second time fails closed.
            assert!(core.connect(&peers, Duration::from_secs(5)).is_err());
        }

        // Build an odd-N (3 user steps -> 4 with auto-close) all-to-all ExchangePlan
        // independently on every rank using only the exchanged RankConnectInfo memories!
        let step_bytes = 16_384u64; // > DEFAULT_STRIPE_CUTOFF_BYTES -> 3-port striped
        let mut digests = Vec::new();
        for core in &mut cores {
            let mems = core.peer_memories.as_ref().unwrap().clone();
            let mut specs = Vec::new();
            for s in 0..3u64 {
                let base_off = s * (n as u64) * step_bytes;
                let sends: Vec<Span> = (0..n)
                    .map(|c| mems[c].hbm.subspan(base_off, step_bytes).unwrap())
                    .collect();
                let mut recvs = vec![vec![None; n]; n];
                for dst in 0..n {
                    for (slot_i, src) in (0..n).filter(|&c| c != dst).enumerate() {
                        recvs[dst][src] = Some(
                            mems[dst]
                                .hbm
                                .subspan(base_off + ((slot_i + 1) as u64) * step_bytes, step_bytes)
                                .unwrap(),
                        );
                    }
                }
                specs.push(ExchangeStepSpec::all_gather(sends, recvs));
            }
            let dtx: Vec<Span> = mems.iter().map(|m| m.dummy_tx).collect();
            let drx: Vec<Span> = mems.iter().map(|m| m.dummy_rx).collect();
            let plan = ExchangePlan::build(
                modules,
                &specs,
                &dtx,
                &drx,
                crate::packets::dag::DEFAULT_STRIPE_CUTOFF_BYTES,
            )?;
            assert_eq!(plan.total_exchange_count(), 4); // 3 user + E_close
            digests.push(plan.schedule_digest());
            register_virtual_plan(core, 0, &plan)?;
        }
        assert!(digests.windows(2).all(|w| w[0] == w[1]));

        // Populate distinct per-rank, per-step TX buffers in virtual HBM.
        {
            let mut guard = cluster.lock().unwrap();
            for (r, rank_state) in guard.ranks.iter_mut().enumerate().take(n) {
                for s in 0..3u64 {
                    let off = (PREFIX + s * (n as u64) * step_bytes) as usize;
                    let fill = ((r as u8) + 1).wrapping_mul(17).wrapping_add(s as u8);
                    rank_state.hbm_data[off..off + step_bytes as usize].fill(fill);
                }
            }
        }

        // Run two consecutive rounds (first full audit + second steady-state audit with
        // opt-in device span timestamps) across independent per-rank OS threads!
        for round in 0..2 {
            let mut handles = Vec::new();
            for mut core in cores.drain(..) {
                core.device_span_timestamps = round == 1;
                handles.push(std::thread::spawn(move || -> std::result::Result<(ParticipantCore<VirtualRankFabric>, ExchangeRunReport), String> {
                    core.arm(0).map_err(|e| e.to_string())?;
                    let report = core.submit_report().map_err(|e| e.to_string())?;
                    Ok((core, report))
                }));
            }
            let mut results = Vec::new();
            for (r, h) in handles.into_iter().enumerate() {
                results.push((r, h.join().unwrap()));
            }
            let errs: Vec<String> = results
                .iter()
                .filter_map(|(r, res)| res.as_ref().err().map(|e| format!("rank {r}: {e}")))
                .collect();
            if !errs.is_empty() {
                return Err(format!("n={n} round={round} failures: {}", errs.join(" | ")).into());
            }
            for (_, res) in results {
                let (core, report) = res.unwrap();
                assert_eq!(report.queue_stats.len(), 1);
                if round == 1 {
                    assert!(report.device_span_ticks.is_some());
                    assert!(report.device_entry_exit_ticks.is_some());
                } else {
                    assert!(report.device_span_ticks.is_none());
                }
                assert!(core.steady_clean);
                cores.push(core);
            }
        }

        // Verify bit-exact received payloads on every rank & every step!
        {
            let guard = cluster.lock().unwrap();
            for (dst, rank_state) in guard.ranks.iter().enumerate().take(n) {
                for s in 0..3u64 {
                    let base_off = PREFIX + s * (n as u64) * step_bytes;
                    for (slot_i, src) in (0..n).filter(|&c| c != dst).enumerate() {
                        let off = (base_off + ((slot_i + 1) as u64) * step_bytes) as usize;
                        let expected = ((src as u8) + 1).wrapping_mul(17).wrapping_add(s as u8);
                        assert!(
                            rank_state.hbm_data[off..off + step_bytes as usize]
                                .iter()
                                .all(|&b| b == expected),
                            "n={n} dst={dst} src={src} step={s} byte mismatch"
                        );
                    }
                }
                assert_eq!(rank_state.sobs, [0; NET_SOB_COUNT as usize]);
            }
        }
    }
    Ok(())
}

#[test]
fn multi_rank_staggered_non_lockstep_submission_and_over_arrival_refusals() -> Result<()> {
    let modules = [0u8, 1];
    let (cluster, mut cores, wire_blobs) =
        build_virtual_participants(&modules, 4 << 20, false, false);
    let peers: Vec<RankConnectInfo> = wire_blobs
        .iter()
        .map(|b| RankConnectInfo::from_bytes(b))
        .collect::<Result<_>>()?;
    for core in &mut cores {
        core.connect(&peers, Duration::from_secs(5))?;
    }
    let mems: Vec<ExchangeMemory> = peers.iter().map(|p| p.memory().unwrap()).collect();
    let step_bytes = 16_384u64; // 3-port striped -> expected_arrivals = 3
    let specs: Vec<_> = (0..2u64)
        .map(|s| {
            let off = s * 2 * step_bytes;
            let sends = vec![
                mems[0].hbm.subspan(off, step_bytes).unwrap(),
                mems[1].hbm.subspan(off, step_bytes).unwrap(),
            ];
            let recvs = vec![
                vec![None, Some(mems[0].hbm.subspan(off + step_bytes, step_bytes).unwrap())],
                vec![Some(mems[1].hbm.subspan(off + step_bytes, step_bytes).unwrap()), None],
            ];
            ExchangeStepSpec::all_gather(sends, recvs)
        })
        .collect();
    let plan = ExchangePlan::build(
        &modules,
        &specs,
        &[mems[0].dummy_tx, mems[1].dummy_tx],
        &[mems[0].dummy_rx, mems[1].dummy_rx],
        crate::packets::dag::DEFAULT_STRIPE_CUTOFF_BYTES,
    )?;
    for core in &mut cores {
        register_virtual_plan(core, 0, &plan)?;
    }
    {
        let mut guard = cluster.lock().unwrap();
        for s in 0..2u64 {
            let off = (PREFIX + s * 2 * step_bytes) as usize;
            guard.ranks[0].hbm_data[off..off + step_bytes as usize].fill(0x31 + s as u8);
            guard.ranks[1].hbm_data[off..off + step_bytes as usize].fill(0x71 + s as u8);
        }
    }

    let mut rank1 = cores.pop().unwrap();
    let mut rank0 = cores.pop().unwrap();

    // Staggered execution: Rank 0 arms AND starts submit_report() BEFORE Rank 1 even calls arm()!
    rank0.arm(0)?;
    let t0 = std::thread::spawn(move || -> std::result::Result<(ParticipantCore<VirtualRankFabric>, ExchangeRunReport), String> {
        let rep = rank0.submit_report().map_err(|e| e.to_string())?;
        Ok((rank0, rep))
    });

    // Wait until Rank 0's step-0 RDMA writes actually arrive in Rank 1's arr[0] (3 arrivals)!
    let wait_start = Instant::now();
    loop {
        if cluster.lock().unwrap().ranks[1].sobs[NET_ARR_OFFSET as usize] == 3 {
            break;
        }
        assert!(wait_start.elapsed() < Duration::from_secs(2), "rank 0 did not send step 0");
        std::thread::sleep(Duration::from_millis(1));
    }

    // Now Rank 1 arms while arr[0] == 3 (early arrivals from staggered Rank 0) and submits!
    rank1.arm(0)?;
    let rep1 = rank1.submit_report()?;
    let (mut rank0, rep0) = t0.join().unwrap().map_err(Box::<dyn std::error::Error>::from)?;
    assert_eq!(rep0.queue_stats.len(), 1);
    assert_eq!(rep1.queue_stats.len(), 1);

    // Verify exact payloads on both ranks and zero residual SOBs.
    {
        let guard = cluster.lock().unwrap();
        for s in 0..2u64 {
            let rx_off = (PREFIX + s * 2 * step_bytes + step_bytes) as usize;
            assert!(guard.ranks[0].hbm_data[rx_off..rx_off + step_bytes as usize]
                .iter()
                .all(|&b| b == 0x71 + s as u8));
            assert!(guard.ranks[1].hbm_data[rx_off..rx_off + step_bytes as usize]
                .iter()
                .all(|&b| b == 0x31 + s as u8));
        }
        assert_eq!(guard.ranks[0].sobs, [0; NET_SOB_COUNT as usize]);
        assert_eq!(guard.ranks[1].sobs, [0; NET_SOB_COUNT as usize]);
    }

    // Negative staggered checks: arr[0] > step0_expected_arrivals (4 > 3) MUST fail closed!
    cluster.lock().unwrap().ranks[0].sobs[NET_ARR_OFFSET as usize] = 4;
    let err = rank0.arm(0).unwrap_err();
    assert!(err.to_string().contains("exceeds step-0 arrival bound"), "{err}");
    assert_eq!(rank0.failed, Some(DrainState::NotDrained)); // active unknown on pre-arm failure

    // Stray arr[1] == 1 on a serial (non-two-in-flight) plan MUST fail closed!
    cluster.lock().unwrap().ranks[1].sobs[(NET_ARR_OFFSET + 1) as usize] = 1;
    let err = rank1.arm(0).unwrap_err();
    assert!(err.to_string().contains("exceeds step-1 arrival bound"), "{err}");
    assert_eq!(rank1.failed, Some(DrainState::NotDrained));
    Ok(())
}

#[test]
fn participant_abort_teardown_drained_and_not_drained_safety_invariants() -> Result<()> {
    let modules = [0u8, 1];
    let make_ready = || -> Result<(Arc<Mutex<VirtualCluster>>, ParticipantCore<VirtualRankFabric>, u8)> {
        let (cluster, mut cores, wire_blobs) =
            build_virtual_participants(&modules, 4 << 20, false, false);
        let peers: Vec<RankConnectInfo> = wire_blobs
            .iter()
            .map(|b| RankConnectInfo::from_bytes(b))
            .collect::<Result<_>>()?;
        for core in &mut cores {
            core.connect(&peers, Duration::from_secs(5))?;
        }
        let mems: Vec<ExchangeMemory> = peers.iter().map(|p| p.memory().unwrap()).collect();
        let tx = [mems[0].hbm.subspan(0, 4096)?, mems[1].hbm.subspan(0, 4096)?];
        let rx = [mems[0].hbm.subspan(4096, 4096)?, mems[1].hbm.subspan(4096, 4096)?];
        let step = ExchangeStepSpec::all_gather(
            tx.to_vec(),
            vec![vec![None, Some(rx[0])], vec![Some(rx[1]), None]],
        );
        let plan = ExchangePlan::build(
            &modules,
            &[step],
            &[mems[0].dummy_tx, mems[1].dummy_tx],
            &[mems[0].dummy_rx, mems[1].dummy_rx],
            0,
        )?;
        let mut rank0 = cores.remove(0);
        register_virtual_plan(&mut rank0, 0, &plan)?;
        let hw0 = rank0.bound_ports[0];
        Ok((cluster, rank0, hw0))
    };

    // 1a. Missing peer deadline with healthy READY ports and drainable compute ->
    //     Section 7.3 teardown issues PROG_ABORT, destroys QPs FIRST, disarms NIC
    //     monitors, drains compute, clears SOBs -> Drained.
    {
        let (cluster, mut rank0, _) = make_ready()?;
        cluster.lock().unwrap().ranks[0].destroy_order_log.clear();
        rank0.timeout = Duration::from_millis(20);
        rank0.arm(0)?;
        let err = rank0.submit_report().unwrap_err();
        assert!(err.to_string().contains("deadline"), "{err}");
        assert_eq!(rank0.failed, Some(DrainState::Drained));
        let guard = cluster.lock().unwrap();
        let log = &guard.ranks[0].destroy_order_log;
        let qp_pos = log.iter().position(|&s| s == "destroy_all_qps").unwrap();
        let mon_pos = log.iter().position(|&s| s == "retire_nic_monitors_only").unwrap();
        let drain_pos = log.iter().position(|&s| s == "drain_compute_cg").unwrap();
        let clear_pos = log.iter().position(|&s| s == "clear_all_sobs").unwrap();
        assert!(qp_pos < mon_pos && mon_pos < drain_pos && drain_pos < clear_pos, "order={log:?}");
        assert_eq!(guard.ranks[0].sobs, [0; NET_SOB_COUNT as usize]);
        // Terminal after abort.
        assert!(rank0.arm(0).is_err());
    }

    // 1b. Mid-drain NIC ARC hardware fault -> fails closed, destroys QPs FIRST,
    //     and conservatively stays NotDrained (never clearing SOBs when a faulted ARC
    //     did not acknowledge PROG_ABORT).
    {
        let (cluster, mut rank0, hw0) = make_ready()?;
        cluster.lock().unwrap().ranks[0].destroy_order_log.clear();
        cluster.lock().unwrap().ranks[0].inject_mid_drain_fault = Some(hw0);
        rank0.arm(0)?;
        let err = rank0.submit_report().unwrap_err();
        assert!(err.to_string().contains("exchange fault"), "{err}");
        assert_eq!(rank0.failed, Some(DrainState::NotDrained));
        let guard = cluster.lock().unwrap();
        assert!(guard.ranks[0].qps_destroyed);
        assert!(!guard.ranks[0].destroy_order_log.contains(&"clear_all_sobs"));
    }

    // 2. Undrainable compute (missing peer + wedged compute) -> NotDrained, SOBs NEVER cleared!
    {
        let (cluster, mut rank0, _) = make_ready()?;
        cluster.lock().unwrap().ranks[0].destroy_order_log.clear();
        rank0.timeout = Duration::from_millis(20);
        cluster.lock().unwrap().ranks[0].undrainable_compute = true;
        rank0.arm(0)?;
        let err = rank0.submit_report().unwrap_err();
        assert!(err.to_string().contains("NOT_DRAINED"), "{err}");
        assert_eq!(rank0.failed, Some(DrainState::NotDrained));
        let guard = cluster.lock().unwrap();
        assert!(guard.ranks[0].qps_destroyed);
        assert!(
            !guard.ranks[0].destroy_order_log.contains(&"clear_all_sobs"),
            "SOBs must NEVER be cleared on NotDrained!"
        );
        assert!(
            guard.ranks[0].sobs[NET_ARR_OFFSET as usize] > 0,
            "bounded release SOB must remain uncleared on NotDrained"
        );
    }

    // 3. NIC monitor disarm failure -> NotDrained, neither compute drain nor SOB clear runs!
    {
        let (cluster, mut rank0, hw0) = make_ready()?;
        cluster.lock().unwrap().ranks[0].destroy_order_log.clear();
        cluster.lock().unwrap().ranks[0].inject_mid_drain_fault = Some(hw0);
        cluster.lock().unwrap().ranks[0].fail_nic_disarm = true;
        rank0.arm(0)?;
        let err = rank0.submit_report().unwrap_err();
        assert!(err.to_string().contains("NOT_DRAINED"), "{err}");
        assert_eq!(rank0.failed, Some(DrainState::NotDrained));
        let guard = cluster.lock().unwrap();
        assert!(guard.ranks[0].qps_destroyed);
        assert!(!guard.ranks[0].destroy_order_log.contains(&"drain_compute_cg"));
        assert!(!guard.ranks[0].destroy_order_log.contains(&"clear_all_sobs"));
    }
    Ok(())
}
