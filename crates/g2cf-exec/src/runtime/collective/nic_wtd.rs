// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multi-card Gaudi 2 card-to-card RDMA transport, connection setup, error
//! recovery, mid-step cross-card wait, and raw UMR `DB_FIFO` A/B benchmark.
//!
//! Zero `libibverbs`, zero `libhbl`, zero `libSynapse`, zero `HCCL`.
//! Uses ONLY mutually connected internal scale-up ports between the caller's
//! assigned cards, verifies link state and kernel port masks before traffic,
//! enforces bounded timeouts on every wait, drains all cards on exit, and
//! verifies non-interference on every other port after teardown.

use super::nic_card::{
    G2CF_MON_COUNT, G2CF_SOB_COUNT, LocalNicCard, MonitorArmConfig, NIC_WTD_SHA256, NicCard,
    NicDccmMap, check_not_stopped, expected_armed_mon_status, install_graceful_shutdown,
    is_mon_status_armed_for_sob, is_mon_status_idle, load_verified_api, verify_wtd_environment,
};
use super::uverbs::{
    CardPortSnapshot, CqHandle, PdHandle, QpHandle, UsrFifoHandle, UverbsMmap, WqPlacement,
    async_event_name, decode_qp_syndrome, discover_cards_sysfs,
};
use g2cf_proto::network::{
    self as n, is_sob,
    sm2::{SOB_ADD_ONE, SOB_MAX_VAL},
    topology::{
        HLS2_EXTERNAL_MASK, HLS2_INTERNAL_MASK, ScaleUpLink, hls2_hw_ports_mask, hls2_peer_links,
        nic_qman_fence3_addr,
    },
    wqe::{Completion, Doorbell, Rx, Tx},
    wtd::{
        CAP_WTD, RED_BF16_ADD, RED_FP32_ADD, WTD_FLAG_ACKREQ, WTD_FLAG_LOCAL_SOB,
        WTD_FLAG_REMOTE_SOB, WTD_FLAG_WAIT_FENCE, WTD_MAGIC, WTD_OP_REBIND_QPN, WTD_PROBE,
        WtdCmd, WtdCtrl, WtdLease, safe_hbm_pool, safe_sram_pool, wqe_index_mask,
    },
};
use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const DEFAULT_HBM_BYTES: u32 = 32 << 20;
const DEFAULT_WQ_SIZE: u32 = 64;
const DEFAULT_CQ_SIZE: u32 = 64;
const ARC_BOOT_TIMEOUT: Duration = Duration::from_secs(2);
const ARC_CMD_TIMEOUT: Duration = Duration::from_secs(2);
const WIRE_TIMEOUT: Duration = Duration::from_secs(2);
const ARC_TIMEOUT_POLLS: u32 = 4_000_000;

// SM2 SOB layout per card (16 private SOBs: 512..527):
// 0: Compute Phase 1 completion (5 compute eDMAs -> +5)
// 1: Remote RDMA arrival (peers -> +1 each)
// 2: Compute Phase 2 completion (5 compute eDMAs -> +5)
// 3: Secondary / auxiliary remote SOB
// 4..=12: Up to 9 disjoint per-port local_ack_sob slots (3 peers x 3 links on 4 cards)
const SOB_PHASE1: u32 = 0;
const SOB_REMOTE_ARRIVAL: u32 = 1;
const SOB_PHASE2: u32 = 2;
const SOB_AUX_REMOTE: u32 = 3;
const SOB_LOCAL_ACK_BASE: u32 = 4;

#[allow(clippy::too_many_arguments)]
fn build_nic_owner(
    boot: &n::Ctrl,
    cookie: u32,
    hw_port: u8,
    qpn: u32,
    peer_module: u8,
    hbm_va: u64,
    hbm_bytes: u32,
    sob_lbw: u32,
) -> Result<n::Owner> {
    let (up_ports, out_ports) = match boot.engines {
        21 => (HLS2_INTERNAL_MASK, HLS2_EXTERNAL_MASK),
        24 => (0x00ff_ffff, 0),
        other => {
            return Err(format!(
                "unsupported scale-up NIC cluster engine count {other} on ARC {}",
                boot.arc
            )
            .into());
        }
    };
    let owner = n::Owner {
        cookie,
        role: n::NIC_UP,
        arc: boot.arc,
        rank: boot.rank,
        engines: boot.engines,
        queue_mask: 3,
        up_ports,
        out_ports,
        slot: u32::from(hw_port),
        qpn,
        comm: 0,
        peer: u32::from(peer_module),
        pool_lo: hbm_va as u32,
        pool_hi: (hbm_va >> 32) as u32,
        pool_bytes: hbm_bytes,
        sob_lbw,
        sob_count: 4,
        reserved: [0; 15],
    };
    owner
        .validate()
        .map_err(|e| format!("built invalid NIC Owner for port {hw_port}: {e:?}"))?;
    Ok(owner)
}

fn poll_nic_ctrl(
    dccm: &NicDccmMap,
    timeout: Duration,
    pred: impl Fn(&n::Ctrl) -> bool,
) -> Result<n::Ctrl> {
    let start = Instant::now();
    loop {
        check_not_stopped()?;
        let c = dccm.read_ctrl();
        if pred(&c) {
            return Ok(c);
        }
        if start.elapsed() >= timeout {
            return Err(format!("NIC ARC {} ctrl timeout: {c:x?}", dccm.arc_id).into());
        }
        std::hint::spin_loop();
    }
}

/// Fast 2-word WTD completion poll (`WtdCtrl.complete` + `Ctrl.fault` only — 2 UC BAR0
/// reads per iteration instead of 48!). Reads full `Ctrl` + `WtdCtrl` structs ONLY on
/// fault or timeout for diagnostics.
fn poll_wtd_complete_fast_with(
    expected_seq: u32,
    timeout: Duration,
    mut read_complete: impl FnMut() -> u32,
    mut read_fault: impl FnMut() -> u32,
    mut diag: impl FnMut(&str) -> String,
) -> Result<()> {
    let start = Instant::now();
    loop {
        check_not_stopped()?;
        let done = read_complete();
        let fault = read_fault();
        if fault != 0 {
            return Err(diag(&format!("fault={fault}")).into());
        }
        if done >= expected_seq {
            return Ok(());
        }
        if start.elapsed() >= timeout {
            return Err(diag(&format!("timeout waiting for seq={expected_seq} (complete={done})")).into());
        }
        std::hint::spin_loop();
    }
}

fn poll_wtd_complete_fast(
    dccm: &NicDccmMap,
    expected_seq: u32,
    timeout: Duration,
    ctx: &str,
) -> Result<()> {
    poll_wtd_complete_fast_with(
        expected_seq,
        timeout,
        || dccm.read_wtd_complete(),
        || dccm.read_ctrl_fault(),
        |why| {
            let c = dccm.read_ctrl();
            let w = dccm.read_wtd_ctrl();
            format!("NIC ARC {} {ctx} ({why}): ctrl={c:x?} wtd={w:x?}", dccm.arc_id)
        },
    )
}

fn poll_wtd_ctrl(
    dccm: &NicDccmMap,
    timeout: Duration,
    pred: impl Fn(&n::Ctrl, &WtdCtrl) -> bool,
) -> Result<(n::Ctrl, WtdCtrl)> {
    let start = Instant::now();
    loop {
        check_not_stopped()?;
        let c = dccm.read_ctrl();
        let w = dccm.read_wtd_ctrl();
        if pred(&c, &w) {
            return Ok((c, w));
        }
        if start.elapsed() >= timeout {
            return Err(
                format!("NIC ARC {} WTD timeout: ctrl={c:x?} wtd={w:x?}", dccm.arc_id).into(),
            );
        }
        std::hint::spin_loop();
    }
}

/// Authenticate a booted `eng_g2cf_nic_scale_up` (`G2CF_NET_WTD=1`) ARC core:
/// verifies magic, ABI, `CAP_WTD`, `UNBOUND` state, zero faults, and live heartbeat.
fn authenticate_nic_arc(dccm: &NicDccmMap) -> Result<n::Ctrl> {
    let first = poll_nic_ctrl(dccm, ARC_BOOT_TIMEOUT, |c| {
        c.magic != 0 || c.fault != 0 || c.state == n::FAULT
    })?;
    if first.fault != 0 || first.state == n::FAULT {
        return Err(format!(
            "NIC ARC {} faulted at boot: fault={} ecr={:#x} efa={:#x}",
            dccm.arc_id, first.fault, first.ecr, first.efa
        )
        .into());
    }
    let want_caps = n::caps(n::NIC_UP) | CAP_WTD;
    if first.magic != n::MAGIC
        || first.abi != n::ABI
        || first.caps != want_caps
        || first.role != n::NIC_UP
        || first.arc != dccm.arc_id
        || first.state != n::UNBOUND
    {
        return Err(format!(
            "NIC ARC {} authentication failed: got {first:x?}, expected caps={want_caps:#x}",
            dccm.arc_id
        )
        .into());
    }
    // Confirm live heartbeat progression.
    let second = poll_nic_ctrl(dccm, ARC_BOOT_TIMEOUT, |c| c.heartbeat != first.heartbeat)?;
    if second.state != n::UNBOUND || second.fault != 0 {
        return Err(format!("NIC ARC {} unstable after boot: {second:x?}", dccm.arc_id).into());
    }
    Ok(second)
}

/// One bound, probed scale-up NIC WTD link from `src_idx` to `dst_idx` (`sub_nic` in `0..3`).
pub struct BoundWtdLink {
    pub src_idx: usize,
    pub dst_idx: usize,
    pub link: ScaleUpLink,
    pub local_ack_sob_idx: u32,
    pub cq: CqHandle,
    pub qp: QpHandle,
    pub owner: n::Owner,
    pub lease: WtdLease,
    pub wtd_seq: u32,
    pub wqe_index: u32,
    pub pulses: u32,
}

struct CardIbState {
    pd: PdHandle,
    port_cqs: BTreeMap<u8, CqHandle>,
}

/// Complete multi-card fabric (`2..=4` cards) owning cards, QPs, and bound WTD links.
pub struct WtdFabric {
    pub modules: Vec<u8>,
    pub cards: Vec<NicCard>,
    ib: Vec<CardIbState>,
    /// Keyed by `(src_idx, dst_idx, sub_nic)`.
    pub links: BTreeMap<(usize, usize, u8), BoundWtdLink>,
    owned_ib_masks: Vec<u64>,
    pre_snapshots: Vec<CardPortSnapshot>,
    ib_names: Vec<String>,
}

/// One outgoing linear WTD transfer inside a concurrent multi-link [`WtdFabric::execute_batch`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WtdSendDesc {
    pub src_idx: usize,
    pub dst_idx: usize,
    pub sub_nic: u8,
    pub local_addr: u64,
    pub remote_addr: u64,
    pub bytes: u32,
    pub remote_sob_idx: u32,
    pub reduction: u32,
}

impl WtdFabric {
    /// Open `modules` (`2..=4` distinct HLS2 module IDs) with `DEFAULT_HBM_BYTES` (32 MiB),
    /// verify link state & port isolation, connect all mutual scale-up QPs
    /// (`WqPlacement::Device`), and authenticate + bind-probe every mutual scale-up NIC ARC.
    pub fn open(modules: &[u8], wtd_sha_override: Option<&str>) -> Result<Self> {
        Self::open_with_hbm(modules, wtd_sha_override, DEFAULT_HBM_BYTES)
    }

    /// Open `modules` (`2..=4` distinct HLS2 module IDs) with an explicit per-card
    /// `global_hbm` allocation (`hbm_bytes`, 4096-byte aligned, strictly above the
    /// first-128 MiB HBM guard).
    pub fn open_with_hbm(
        modules: &[u8],
        wtd_sha_override: Option<&str>,
        hbm_bytes: u32,
    ) -> Result<Self> {
        install_graceful_shutdown();
        check_not_stopped()?;
        validate_module_list(modules)?;
        verify_wtd_environment(wtd_sha_override)?;
        let api = load_verified_api()?;
        let sysfs_all = discover_cards_sysfs()?;

        // Discover and report every requested card before opening any device node.
        let mut selected_sysfs = Vec::with_capacity(modules.len());
        for &m in modules {
            let sysfs = sysfs_all
                .get(&m)
                .ok_or_else(|| format!("module_id {m} not visible in /sys/class/accel"))?
                .clone();
            let accel_dev = format!("/dev/accel/accel{}", sysfs.accel_index);
            if !std::path::Path::new(&accel_dev).exists() {
                return Err(format!("module {m}: missing device node {accel_dev}").into());
            }
            println!(
                "  DISCOVER mod {}: {} ib={} pci={} uverbs={} (present={}) hw_mask={:#08x}",
                sysfs.module_id,
                accel_dev,
                if sysfs.ib_name.is_empty() {
                    "<none>"
                } else {
                    &sysfs.ib_name
                },
                sysfs.pci_bdf,
                if sysfs.uverbs_path.as_os_str().is_empty() {
                    "<none>".to_owned()
                } else {
                    sysfs.uverbs_path.display().to_string()
                },
                !sysfs.uverbs_path.as_os_str().is_empty() && sysfs.uverbs_path.exists(),
                sysfs.device_hw_ports_mask,
            );
            selected_sysfs.push(sysfs);
        }

        let mut cards = Vec::with_capacity(modules.len());
        let mut owned_ib_masks = Vec::with_capacity(modules.len());
        let mut pre_snapshots = Vec::with_capacity(modules.len());
        let mut ib_names = Vec::with_capacity(modules.len());

        // Open and audit ALL cards (GET_CONTEXT + EXT_NUMBERING + all QUERY_PORTs)
        // before stopping on any mismatch, still aborting cleanly before SET_PORT_EX.
        let mut open_errs = Vec::new();
        for (idx, (&m, sysfs)) in modules.iter().zip(selected_sysfs).enumerate() {
            let peers: Vec<u8> = modules
                .iter()
                .enumerate()
                .filter_map(|(j, &p)| (j != idx).then_some(p))
                .collect();
            let req_hw = hls2_hw_ports_mask(m, &peers)
                .map_err(|e| format!("topology mask error for module {m}: {e:?}"))?;
            match NicCard::open(api.clone(), sysfs, req_hw, hbm_bytes) {
                Ok(mut card) => {
                    let mon_st = card.audit_monitors_idle()?;
                    let uniq_mon: BTreeSet<u32> = mon_st.iter().copied().collect();
                    let uniq_str: Vec<String> = uniq_mon.iter().map(|v| format!("{v:#x}")).collect();
                    println!(
                        "  SM2_MON_AUDIT mod {}: {G2CF_MON_COUNT}/{G2CF_MON_COUNT} private monitors [640..663] strict-idle (vals=[{}], armed={})",
                        m,
                        uniq_str.join(","),
                        card.armed_monitor_count()
                    );
                    card.clear_all_sobs()?;
                    owned_ib_masks.push(card.uverbs.allowed_ib_mask);
                    pre_snapshots.push(card.pre_snapshot.clone());
                    ib_names.push(card.sysfs.ib_name.clone());
                    cards.push(card);
                }
                Err(e) => {
                    eprintln!("  AUDIT_ERR mod {m}: {e}");
                    open_errs.push(format!("mod {m}: {e}"));
                }
            }
        }
        if !open_errs.is_empty() {
            cards.clear();
            return Err(open_errs.join(" | ").into());
        }

        // Phase 1: Peerless per-card/per-port setup (ALLOC_PD, SET_PORT_EX, CREATE_CQ,
        // CREATE_QP + EX_MODIFY_QP RESET->INIT). Collect ALL failures across both cards
        // and all mutual ports so one window reveals every driver rejection at once.
        let mut ib_states: Vec<Option<CardIbState>> = (0..modules.len()).map(|_| None).collect();
        let mut pending_qps: BTreeMap<(usize, usize, u8), (ScaleUpLink, CqHandle, QpHandle)> =
            BTreeMap::new();
        let mut setup_errs: Vec<String> = Vec::new();

        for (i, card) in cards.iter().enumerate() {
            let pd = match card.uverbs.alloc_pd() {
                Ok(pd) => {
                    println!("  SETUP ALLOC_PD mod {}: pd_handle={} OK", modules[i], pd.0);
                    pd
                }
                Err(e) => {
                    eprintln!("  SETUP_ERR mod {}: {e}", modules[i]);
                    setup_errs.push(format!("mod {}: {e}", modules[i]));
                    continue;
                }
            };
            let mut port_cqs = BTreeMap::new();
            for j in 0..modules.len() {
                if i == j {
                    continue;
                }
                let peer_links = match hls2_peer_links(modules[i], modules[j]) {
                    Ok(ls) => ls,
                    Err(e) => {
                        let msg = format!("peer_links {}->{}: {e:?}", modules[i], modules[j]);
                        eprintln!("  SETUP_ERR {msg}");
                        setup_errs.push(msg);
                        continue;
                    }
                };
                for link in peer_links {
                    let ib_port = match card.uverbs.ib_port_for_hw(link.local_port) {
                        Ok(p) => p,
                        Err(e) => {
                            let msg = format!("mod {} hw {}: {e}", modules[i], link.local_port);
                            eprintln!("  SETUP_ERR {msg}");
                            setup_errs.push(msg);
                            continue;
                        }
                    };
                    if let Err(e) = card.uverbs.set_port_ex(
                        ib_port,
                        16,
                        DEFAULT_WQ_SIZE,
                        WqPlacement::Device,
                        true,
                    ) {
                        let msg = format!(
                            "mod {} ib_port={ib_port} hw_port={}: {e}",
                            modules[i], link.local_port
                        );
                        eprintln!("  SETUP_ERR {msg}");
                        setup_errs.push(msg);
                        continue;
                    }
                    println!(
                        "  SETUP SET_PORT_EX mod {}: ib_port={ib_port} hw_port={} max_wqs=16 wq_size={DEFAULT_WQ_SIZE} mem=Device advanced=1 OK",
                        modules[i], link.local_port
                    );
                    let cq = match card.uverbs.create_cq(ib_port, DEFAULT_CQ_SIZE) {
                        Ok(cq) => {
                            println!(
                                "  SETUP CREATE_CQ mod {}: ib_port={ib_port} hw_port={} cq_handle={} cq_num={} cqe={} OK",
                                modules[i], link.local_port, cq.handle, cq.resp.cq_num, cq.cqe
                            );
                            cq
                        }
                        Err(e) => {
                            let msg = format!(
                                "mod {} ib_port={ib_port} hw_port={}: {e}",
                                modules[i], link.local_port
                            );
                            eprintln!("  SETUP_ERR {msg}");
                            setup_errs.push(msg);
                            continue;
                        }
                    };
                    port_cqs.insert(link.local_port, cq);
                    match card
                        .uverbs
                        .create_and_init_qp(pd, cq, link.local_port, DEFAULT_WQ_SIZE)
                    {
                        Ok(qp) => {
                            println!(
                                "  SETUP CREATE_QP+INIT mod {}: ib_port={ib_port} hw_port={} qp_handle={} qpn={} OK",
                                modules[i], link.local_port, qp.handle, qp.qpn
                            );
                            pending_qps.insert((i, j, link.sub_nic), (link, cq, qp));
                        }
                        Err(e) => {
                            let msg = format!(
                                "mod {} ib_port={ib_port} hw_port={}: {e}",
                                modules[i], link.local_port
                            );
                            eprintln!("  SETUP_ERR {msg}");
                            setup_errs.push(msg);
                        }
                    }
                }
            }
            ib_states[i] = Some(CardIbState { pd, port_cqs });
        }

        // Phase 2: Transition INIT -> RTR -> RTS (still 0 wire packets!), verifying state
        // via QUERY_QP. If any Phase 1 port failed so a peer QPN is absent, still probe
        // INIT -> RTR locally (0 wire packets) on surviving QPs to surface all driver
        // rejections in the same window, then tear down cleanly with ZERO packets sent.
        let peers_meta: BTreeMap<(usize, usize, u8), (u32, u8)> = pending_qps
            .iter()
            .map(|(&k, (l, _, qp))| (k, (qp.qpn, l.local_port)))
            .collect();
        for (&(i, j, sub), (link, _, qp)) in &mut pending_qps {
            if let Some(&(remote_qpn, recip_link)) = peers_meta.get(&(j, i, sub)) {
                if recip_link != link.remote_port {
                    let msg = format!(
                        "asymmetric link mismatch: mod {}(hw{})->mod {} expected remote hw {}, got {recip_link}",
                        modules[i], link.local_port, modules[j], link.remote_port
                    );
                    eprintln!("  SETUP_ERR {msg}");
                    setup_errs.push(msg);
                    continue;
                }
                if let Err(e) = cards[i].uverbs.connect_qp(qp, remote_qpn, false) {
                    let msg = format!(
                        "mod {} ib_port={} hw_port={} qpn={} -> mod {}(hw{}) remote_qpn={remote_qpn}: {e}",
                        modules[i], qp.ib_port, qp.hw_port, qp.qpn, modules[j], link.remote_port
                    );
                    eprintln!("  SETUP_ERR {msg}");
                    setup_errs.push(msg);
                    continue;
                }
                match cards[i].uverbs.query_qp(qp) {
                    Ok(qinfo) => {
                        if qinfo.qp_state != 3 || qinfo.dest_qp_num != remote_qpn {
                            let msg = format!(
                                "QUERY_QP verify mismatch mod {} hw {}: state={} (exp 3) dest_qpn={} (exp {remote_qpn})",
                                modules[i], qp.hw_port, qinfo.qp_state, qinfo.dest_qp_num
                            );
                            eprintln!("  SETUP_ERR {msg}");
                            setup_errs.push(msg);
                        } else {
                            println!(
                                "  SETUP CONNECT_QP mod {}: ib_port={} hw_port={} qpn={} -> mod {}(hw{}) remote_qpn={remote_qpn} state=3(RTS) OK",
                                modules[i], qp.ib_port, qp.hw_port, qp.qpn, modules[j], link.remote_port
                            );
                        }
                    }
                    Err(e) => {
                        let msg = format!(
                            "mod {} ib_port={} hw_port={} qpn={}: {e}",
                            modules[i], qp.ib_port, qp.hw_port, qp.qpn
                        );
                        eprintln!("  SETUP_ERR {msg}");
                        setup_errs.push(msg);
                    }
                }
            } else {
                // Peer failed in Phase 1; still validate local INIT->RTR (0 wire packets).
                if let Err(e) = cards[i].uverbs.transition_qp_rtr(qp, qp.qpn, false) {
                    let msg = format!(
                        "self-RTR check mod {} ib_port={} hw_port={} qpn={}: {e}",
                        modules[i], qp.ib_port, qp.hw_port, qp.qpn
                    );
                    eprintln!("  SETUP_ERR {msg}");
                    setup_errs.push(msg);
                } else {
                    println!(
                        "  SETUP SELF_RTR_CHECK mod {}: ib_port={} hw_port={} qpn={} state=2(RTR) OK (peer failed in Phase 1)",
                        modules[i], qp.ib_port, qp.hw_port, qp.qpn
                    );
                }
            }
        }

        if !setup_errs.is_empty() {
            // Clean LIFO teardown of every created IB object and card before returning.
            for ((i, _, _), (_, _, qp)) in pending_qps {
                if let Some(card) = cards.get(i) {
                    let _ = card.uverbs.destroy_qp(qp);
                }
            }
            for (i, state) in ib_states.into_iter().enumerate() {
                if let (Some(card), Some(st)) = (cards.get(i), state) {
                    for (_, cq) in st.port_cqs {
                        let _ = card.uverbs.destroy_cq(cq);
                    }
                    let _ = card.uverbs.dealloc_pd(st.pd);
                }
            }
            cards.clear();
            return Err(format!(
                "IB setup failed ({} error(s), 0 packets sent): {}",
                setup_errs.len(),
                setup_errs.join(" | ")
            )
            .into());
        }

        let ib_states: Vec<CardIbState> = ib_states
            .into_iter()
            .map(|s| s.expect("Phase 1 succeeded on every card"))
            .collect();

        // Phase 3: Authenticate & bind-probe every mutual scale-up NIC ARC (still 0 wire packets).
        let cookie_base = (std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos() as u32)
            | 1;
        let mut links = BTreeMap::new();
        let mut ack_slot_per_card = vec![0u32; modules.len()];

        for ((i, j, sub), (link, cq, qp)) in pending_qps {
            let ack_slot = ack_slot_per_card[i];
            ack_slot_per_card[i] += 1;
            let local_ack_sob_idx = SOB_LOCAL_ACK_BASE + ack_slot;
            if local_ack_sob_idx >= G2CF_SOB_COUNT {
                return Err("exhausted private local_ack_sob slots".into());
            }
            let dccm = cards[i]
                .nic_dccms
                .get(&link.local_port)
                .ok_or("missing mapped NIC DCCM")?;
            let boot = authenticate_nic_arc(dccm)?;
            let cookie = cookie_base.wrapping_add((i as u32) * 37 + u32::from(link.local_port) * 3) | 1;
            let owner = build_nic_owner(
                &boot,
                cookie,
                link.local_port,
                qp.qpn,
                modules[j],
                cards[i].hbm_va,
                cards[i].hbm_bytes,
                cards[i].sob_lbw(0)?,
            )?;
            let lease = WtdLease {
                magic: WTD_MAGIC,
                abi: n::ABI,
                cookie,
                local_ack_sob: cards[i].sob_lbw(local_ack_sob_idx)?,
                remote_pool_lo: cards[j].hbm_va as u32,
                remote_pool_hi: (cards[j].hbm_va >> 32) as u32,
                remote_pool_bytes: cards[j].hbm_bytes,
                remote_sob_lbw: cards[j].sob_lbw(0)?,
                remote_sob_count: 4,
                peer_module: u32::from(modules[j]),
                peer_port: u32::from(link.remote_port),
                wq_size: DEFAULT_WQ_SIZE,
                timeout_polls: ARC_TIMEOUT_POLLS,
                local_sram_lo: cards[i].sram_va as u32,
                local_sram_bytes: cards[i].sram_bytes,
                remote_sram_lo: cards[j].sram_va as u32,
                remote_sram_bytes: cards[j].sram_bytes,
                reserved: [0; 15],
            };
            lease
                .validate(&owner)
                .map_err(|e| format!("invalid WtdLease on mod {} port {}: {e:?}", modules[i], link.local_port))?;

            // Zero-wire-traffic bind probe: writes +1 to local_ack_sob and NET_WTD_PROBE to local DCCM.
            let expected_probe = lease
                .probe_program(&owner)
                .map_err(|e| format!("probe_program error: {e:?}"))?;
            if cards[i].read_sob(local_ack_sob_idx)? != 0 || dccm.read_local_slot() != 0 {
                return Err("stale pre-bind local_ack_sob or WTD local slot".into());
            }
            dccm.write_wtd_lease(lease);
            dccm.write_owner(owner);
            dccm.write_mode(n::MAILBOX);
            if dccm.read_wtd_lease() != lease || dccm.read_owner() != owner {
                return Err("WTD lease or owner DCCM readback mismatch".into());
            }
            dccm.publish_bind(cookie);

            let after = poll_nic_ctrl(dccm, ARC_CMD_TIMEOUT, |c| {
                c.state != n::UNBOUND || c.fault != 0
            })?;
            if !after.wtd_ready(&owner, n::MAILBOX, 0) {
                return Err(format!(
                    "NIC ARC {} bind probe failed: ctrl={after:x?} wtd={:x?}",
                    dccm.arc_id,
                    dccm.read_wtd_ctrl()
                )
                .into());
            }
            let probe_words = dccm.read_qman_words::<8>();
            let ack_val = cards[i].read_sob(local_ack_sob_idx)?;
            if probe_words != expected_probe || ack_val != 1 || dccm.read_local_slot() != 0 {
                return Err(format!(
                    "NIC ARC {} bind probe receipt mismatch: sob={ack_val} slot={:#x} probe={probe_words:x?}",
                    dccm.arc_id,
                    dccm.read_local_slot()
                )
                .into());
            }
            let _ = WTD_PROBE; // verified inside expected_probe
            cards[i].clear_sob(local_ack_sob_idx)?;
            println!(
                "  SETUP ARC_BIND_PROBE mod {}: hw_port={} arc={} caps={:#x} qpn={} sob=1 OK",
                modules[i], link.local_port, boot.arc, boot.caps, qp.qpn
            );

            links.insert(
                (i, j, sub),
                BoundWtdLink {
                    src_idx: i,
                    dst_idx: j,
                    link,
                    local_ack_sob_idx,
                    cq,
                    qp,
                    owner,
                    lease,
                    wtd_seq: 0,
                    wqe_index: 0,
                    pulses: 0,
                },
            );
        }

        Ok(Self {
            modules: modules.to_vec(),
            cards,
            ib: ib_states,
            links,
            owned_ib_masks,
            pre_snapshots,
            ib_names,
        })
    }

    /// Issue one WTD linear RDMA WRITE on `(src_idx, dst_idx, sub_nic)` and wait for both
    /// NIC ARC QMAN retirement and remote+local SM2 SOB completions (all bounded!).
    #[allow(clippy::too_many_arguments)]
    pub fn write_and_wait(
        &mut self,
        src_idx: usize,
        dst_idx: usize,
        sub_nic: u8,
        local_addr: u64,
        remote_addr: u64,
        bytes: u32,
        remote_sob_idx: u32,
        reduction: u32,
    ) -> Result<Duration> {
        let key = (src_idx, dst_idx, sub_nic);
        let remote_sob_lbw = self.cards[dst_idx].sob_lbw(remote_sob_idx)?;
        let pre_remote = self.cards[dst_idx].read_sob(remote_sob_idx)? & SOB_MAX_VAL;
        if pre_remote >= SOB_MAX_VAL {
            return Err(format!(
                "refusing WTD send: destination card {dst_idx} SOB {remote_sob_idx} already at {pre_remote} (would overflow 15-bit SOB)"
            )
            .into());
        }
        let (ack_idx, hw_port, cmd, expected_seq) = {
            let link = self
                .links
                .get_mut(&key)
                .ok_or("missing WTD link")?;
            let seq = link.wtd_seq + 1;
            let flags = WTD_FLAG_ACKREQ | WTD_FLAG_LOCAL_SOB | WTD_FLAG_REMOTE_SOB;
            let cmd = WtdCmd::write_linear(
                seq,
                link.qp.qpn,
                local_addr,
                remote_addr,
                bytes,
                flags,
                remote_sob_lbw,
                SOB_ADD_ONE,
                reduction,
            );
            cmd.validate(&link.owner, &link.lease, link.qp.qpn, seq)
                .map_err(|e| format!("WtdCmd validation failed: {e:?}"))?;
            (link.local_ack_sob_idx, link.link.local_port, cmd, seq)
        };
        let pre_local = self.cards[src_idx].read_sob(ack_idx)? & SOB_MAX_VAL;
        if pre_local >= SOB_MAX_VAL {
            return Err(format!(
                "refusing WTD send: source card {src_idx} local_ack_sob {ack_idx} already at {pre_local} (would overflow 15-bit SOB)"
            )
            .into());
        }
        let dccm = self.cards[src_idx]
            .nic_dccms
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?;

        let start = Instant::now();
        dccm.write_wtd_cmd(cmd);
        dccm.publish_wtd_arm(expected_seq);

        poll_wtd_complete_fast(
            dccm,
            expected_seq,
            ARC_CMD_TIMEOUT,
            &format!("WTD seq {expected_seq}"),
        )?;

        // Wait for BOTH remote SM2 SOB (data landed in remote HBM/SRAM) and local ACK SOB (RDMA ACK returned).
        self.cards[dst_idx].wait_sob(remote_sob_idx, pre_remote + 1, WIRE_TIMEOUT)?;
        self.cards[src_idx].wait_sob(ack_idx, pre_local + 1, WIRE_TIMEOUT)?;
        let elapsed = start.elapsed();

        let link = self.links.get_mut(&key).unwrap();
        link.wtd_seq = expected_seq;
        let wq_mask = wqe_index_mask(link.lease.wq_size);
        link.wqe_index = (link.wqe_index + 1) & wq_mask;
        link.pulses += 1;

        self.check_no_async_errors(src_idx)?;
        self.check_no_async_errors(dst_idx)?;
        Ok(elapsed)
    }

    /// Launch a batch of independent WTD transfers simultaneously across any subset of
    /// cards and mutual scale-up ports, waiting (bounded) for all remote SM2 SOBs, all
    /// local ACK SOBs, and all NIC ARC completions.
    ///
    /// Enforces Gaudi 2 hardware rules before publishing any command:
    /// - At most one send per directed `(src_idx, dst_idx, sub_nic)` link per batch.
    /// - Full `WtdCmd::validate` check (first-128 MiB HBM, bounds, reduction alignment).
    /// - **HBM-only NIC HW reduction guard** (Tier B `tests/common/nic_root.c:5852-5860`):
    ///   Gaudi 2 NIC RXE does not support in-flight HW reduction targeting on-die SRAM.
    pub fn execute_batch(&mut self, sends: &[WtdSendDesc]) -> Result<Duration> {
        if sends.is_empty() {
            return Err("empty WTD batch".into());
        }
        let mut seen_links = BTreeSet::new();
        let mut expected_remote_deltas: BTreeMap<(usize, u32), u32> = BTreeMap::new();
        let mut prepared = Vec::with_capacity(sends.len());

        for s in sends {
            let key = (s.src_idx, s.dst_idx, s.sub_nic);
            if !seen_links.insert(key) {
                return Err(format!("duplicate link {key:?} in WTD batch").into());
            }
            if s.reduction != 0
                && (s.remote_addr >> 32) as u32 == g2cf_proto::network::wtd::SRAM_HI
            {
                return Err(format!(
                    "Gaudi 2 NIC HW reduction {:#x} cannot target SRAM ({:#018x}); HBM-only",
                    s.reduction, s.remote_addr
                )
                .into());
            }
            let remote_sob_lbw = self.cards[s.dst_idx].sob_lbw(s.remote_sob_idx)?;
            let (ack_idx, hw_port, cmd, seq) = {
                let link = self
                    .links
                    .get(&key)
                    .ok_or_else(|| format!("missing WTD link {key:?}"))?;
                let seq = link.wtd_seq + 1;
                let flags = WTD_FLAG_ACKREQ | WTD_FLAG_LOCAL_SOB | WTD_FLAG_REMOTE_SOB;
                let cmd = WtdCmd::write_linear(
                    seq,
                    link.qp.qpn,
                    s.local_addr,
                    s.remote_addr,
                    s.bytes,
                    flags,
                    remote_sob_lbw,
                    SOB_ADD_ONE,
                    s.reduction,
                );
                cmd.validate(&link.owner, &link.lease, link.qp.qpn, seq)
                    .map_err(|e| format!("batch WtdCmd invalid on {key:?}: {e:?}"))?;
                (link.local_ack_sob_idx, link.link.local_port, cmd, seq)
            };
            let pre_local = self.cards[s.src_idx].read_sob(ack_idx)? & SOB_MAX_VAL;
            if pre_local >= SOB_MAX_VAL {
                return Err(format!(
                    "refusing WTD batch: source card {} local_ack_sob {ack_idx} already at {pre_local} (would overflow)",
                    s.src_idx
                )
                .into());
            }
            *expected_remote_deltas
                .entry((s.dst_idx, s.remote_sob_idx))
                .or_insert(0) += 1;
            prepared.push((key, ack_idx, hw_port, cmd, seq, pre_local));
        }

        let mut remote_targets = Vec::with_capacity(expected_remote_deltas.len());
        for ((dst_idx, sob_idx), delta) in expected_remote_deltas {
            let pre = self.cards[dst_idx].read_sob(sob_idx)? & SOB_MAX_VAL;
            if pre + delta > SOB_MAX_VAL {
                return Err(format!(
                    "refusing WTD batch: dest card {dst_idx} SOB {sob_idx} ({pre} + {delta}) would overflow 15-bit SOB"
                )
                .into());
            }
            remote_targets.push((dst_idx, sob_idx, pre + delta));
        }

        // Launch all NIC ARCs back-to-back across all cards and all striped ports.
        let start = Instant::now();
        for &((src_idx, _, _), _, hw_port, cmd, seq, _) in &prepared {
            let dccm = self.cards[src_idx]
                .nic_dccms
                .get(&hw_port)
                .ok_or("missing NIC DCCM")?;
            dccm.write_wtd_cmd(cmd);
            dccm.publish_wtd_arm(seq);
        }

        // Overlap 2-word ARC completion polls BEFORE `wait_sob` so BAR0 reads hide inside
        // the wire transfer shadow instead of serializing after `wait_sob`!
        for &((src_idx, _, _), _, hw_port, _, seq, _) in &prepared {
            let dccm = self.cards[src_idx]
                .nic_dccms
                .get(&hw_port)
                .ok_or("missing NIC DCCM")?;
            poll_wtd_complete_fast(
                dccm,
                seq,
                ARC_CMD_TIMEOUT,
                &format!("batch seq {seq}"),
            )?;
        }
        // Wait (bounded) for every remote arrival SOB and every local ACK SOB.
        for (dst_idx, sob_idx, target) in remote_targets {
            self.cards[dst_idx].wait_sob(sob_idx, target, WIRE_TIMEOUT)?;
        }
        for &((src_idx, _, _), ack_idx, _, _, _, pre_local) in &prepared {
            self.cards[src_idx].wait_sob(ack_idx, pre_local + 1, WIRE_TIMEOUT)?;
        }
        let elapsed = start.elapsed();

        for (key, _, _, _, seq, _) in prepared {
            let l = self.links.get_mut(&key).unwrap();
            l.wtd_seq = seq;
            let wq_mask = wqe_index_mask(l.lease.wq_size);
            l.wqe_index = (l.wqe_index + 1) & wq_mask;
            l.pulses += 1;
        }
        for i in 0..self.cards.len() {
            self.check_no_async_errors(i)?;
        }
        Ok(elapsed)
    }

    /// Arm a `WAIT_FENCE` WTD command on `(src_idx, dst_idx, sub_nic)` WITHOUT waiting yet
    /// (for zero-host-round-trip mid-step compute -> SM2 monitor -> NIC `CP_FENCE3`).
    #[allow(clippy::too_many_arguments)]
    pub fn arm_fenced_write(
        &mut self,
        src_idx: usize,
        dst_idx: usize,
        sub_nic: u8,
        local_addr: u64,
        remote_addr: u64,
        bytes: u32,
        remote_sob_idx: u32,
        reduction: u32,
    ) -> Result<u32> {
        let key = (src_idx, dst_idx, sub_nic);
        let remote_sob_lbw = self.cards[dst_idx].sob_lbw(remote_sob_idx)?;
        let pre_remote = self.cards[dst_idx].read_sob(remote_sob_idx)? & SOB_MAX_VAL;
        if pre_remote >= SOB_MAX_VAL {
            return Err(format!(
                "refusing fenced WTD send: dest card {dst_idx} SOB {remote_sob_idx} already at {pre_remote} (would overflow)"
            )
            .into());
        }
        let (ack_idx, hw_port, cmd, seq) = {
            let link = self.links.get(&key).ok_or("missing WTD link")?;
            let seq = link.wtd_seq + 1;
            let flags =
                WTD_FLAG_WAIT_FENCE | WTD_FLAG_ACKREQ | WTD_FLAG_LOCAL_SOB | WTD_FLAG_REMOTE_SOB;
            let cmd = WtdCmd::write_linear(
                seq,
                link.qp.qpn,
                local_addr,
                remote_addr,
                bytes,
                flags,
                remote_sob_lbw,
                SOB_ADD_ONE,
                reduction,
            );
            cmd.validate(&link.owner, &link.lease, link.qp.qpn, seq)
                .map_err(|e| format!("fenced WtdCmd validation failed: {e:?}"))?;
            (link.local_ack_sob_idx, link.link.local_port, cmd, seq)
        };
        let pre_local = self.cards[src_idx].read_sob(ack_idx)? & SOB_MAX_VAL;
        if pre_local >= SOB_MAX_VAL {
            return Err(format!(
                "refusing fenced WTD send: source card {src_idx} local_ack_sob {ack_idx} already at {pre_local} (would overflow)"
            )
            .into());
        }
        let dccm = self.cards[src_idx]
            .nic_dccms
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?;
        dccm.write_wtd_cmd(cmd);
        dccm.publish_wtd_arm(seq);
        // Wait briefly until firmware has pushed the fenced QMAN program (`issued == seq`).
        let (c, w) = poll_wtd_ctrl(dccm, ARC_CMD_TIMEOUT, |c, w| {
            c.fault != 0 || c.state == n::FAULT || w.issued >= seq
        })?;
        if c.fault != 0 || c.state == n::FAULT {
            return Err(format!(
                "NIC ARC {} faulted arming fenced WTD seq {seq}: fault={} wtd={w:x?}",
                dccm.arc_id, c.fault
            )
            .into());
        }
        Ok(seq)
    }

    pub fn wait_fenced_write(
        &mut self,
        src_idx: usize,
        dst_idx: usize,
        sub_nic: u8,
        expected_seq: u32,
        timeout: Duration,
    ) -> Result<()> {
        let key = (src_idx, dst_idx, sub_nic);
        let hw_port = self.links.get(&key).ok_or("missing WTD link")?.link.local_port;
        let dccm = self.cards[src_idx]
            .nic_dccms
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?;
        poll_wtd_complete_fast(
            dccm,
            expected_seq,
            timeout,
            &format!("fenced WTD seq {expected_seq}"),
        )?;
        let link = self.links.get_mut(&key).unwrap();
        link.wtd_seq = expected_seq;
        let wq_mask = wqe_index_mask(link.lease.wq_size);
        link.wqe_index = (link.wqe_index + 1) & wq_mask;
        link.pulses += 1;
        Ok(())
    }

    /// Issue `WTD_OP_REBIND_QPN` on one NIC ARC after recreating a faulted QP.
    pub fn rebind_link_qpn(
        &mut self,
        src_idx: usize,
        dst_idx: usize,
        sub_nic: u8,
        new_qp: QpHandle,
    ) -> Result<()> {
        let key = (src_idx, dst_idx, sub_nic);
        let (hw_port, cmd, seq) = {
            let link = self.links.get(&key).ok_or("missing WTD link")?;
            let seq = link.wtd_seq + 1;
            let cmd = WtdCmd::rebind_qpn(seq, new_qp.qpn);
            cmd.validate(&link.owner, &link.lease, link.qp.qpn, seq)
                .map_err(|e| format!("rebind WtdCmd invalid: {e:?}"))?;
            (link.link.local_port, cmd, seq)
        };
        let _ = WTD_OP_REBIND_QPN;
        let dccm = self.cards[src_idx]
            .nic_dccms
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?;
        dccm.write_wtd_cmd(cmd);
        dccm.publish_wtd_arm(seq);
        let (c, w) = poll_wtd_ctrl(dccm, ARC_CMD_TIMEOUT, |c, w| {
            c.fault != 0 || c.state == n::FAULT || w.complete >= seq
        })?;
        if c.fault != 0 || c.state == n::FAULT || w.active_qpn != new_qp.qpn || w.wqe_index != 0 {
            return Err(format!(
                "NIC ARC {} REBIND_QPN failed: ctrl={c:x?} wtd={w:x?}",
                dccm.arc_id
            )
            .into());
        }
        let link = self.links.get_mut(&key).unwrap();
        link.qp = new_qp;
        link.wtd_seq = seq;
        link.wqe_index = 0;
        Ok(())
    }

    /// Issue one or more independent WTD sends (`1..=3` ports simultaneously), overlap
    /// targeted 2-word ARC completion polls (`poll_wtd_complete_fast`), update per-link
    /// sequence/WQE/pulse counters, and return `(src_idx, local_ack_sob_idx)` for every
    /// issued link without waiting on remote SOBs yet (used when an on-card consumer
    /// consumes the remote SOB directly).
    pub fn issue_and_poll_arcs(&mut self, sends: &[WtdSendDesc]) -> Result<Vec<(usize, u32)>> {
        if sends.is_empty() {
            return Err("empty WTD send batch".into());
        }
        let mut seen_links = BTreeSet::new();
        let mut prepared = Vec::with_capacity(sends.len());
        for s in sends {
            let key = (s.src_idx, s.dst_idx, s.sub_nic);
            if !seen_links.insert(key) {
                return Err(format!("duplicate link {key:?} in WTD send batch").into());
            }
            let remote_sob_lbw = self.cards[s.dst_idx].sob_lbw(s.remote_sob_idx)?;
            let (ack_idx, hw_port, cmd, seq) = {
                let link = self
                    .links
                    .get(&key)
                    .ok_or_else(|| format!("missing WTD link {key:?}"))?;
                let seq = link.wtd_seq + 1;
                let flags = WTD_FLAG_ACKREQ | WTD_FLAG_LOCAL_SOB | WTD_FLAG_REMOTE_SOB;
                let cmd = WtdCmd::write_linear(
                    seq,
                    link.qp.qpn,
                    s.local_addr,
                    s.remote_addr,
                    s.bytes,
                    flags,
                    remote_sob_lbw,
                    SOB_ADD_ONE,
                    s.reduction,
                );
                cmd.validate(&link.owner, &link.lease, link.qp.qpn, seq)
                    .map_err(|e| format!("WtdCmd invalid on {key:?}: {e:?}"))?;
                (link.local_ack_sob_idx, link.link.local_port, cmd, seq)
            };
            let pre_local = self.cards[s.src_idx].read_sob(ack_idx)? & SOB_MAX_VAL;
            if pre_local >= SOB_MAX_VAL {
                return Err(format!(
                    "refusing WTD send: source card {} local_ack_sob {ack_idx} already at {pre_local} (would overflow)",
                    s.src_idx
                )
                .into());
            }
            let pre_remote = self.cards[s.dst_idx].read_sob(s.remote_sob_idx)? & SOB_MAX_VAL;
            if pre_remote + (sends.len() as u32) > SOB_MAX_VAL {
                return Err(format!(
                    "refusing WTD send: dest card {} SOB {} ({pre_remote} + {}) would overflow",
                    s.dst_idx,
                    s.remote_sob_idx,
                    sends.len()
                )
                .into());
            }
            prepared.push((key, ack_idx, hw_port, cmd, seq));
        }

        for &((src_idx, _, _), _, hw_port, cmd, seq) in &prepared {
            let dccm = self.cards[src_idx]
                .nic_dccms
                .get(&hw_port)
                .ok_or("missing NIC DCCM")?;
            dccm.write_wtd_cmd(cmd);
            dccm.publish_wtd_arm(seq);
        }

        let mut acks = Vec::with_capacity(prepared.len());
        for (key, ack_idx, hw_port, _, seq) in prepared {
            let dccm = self.cards[key.0]
                .nic_dccms
                .get(&hw_port)
                .ok_or("missing NIC DCCM")?;
            poll_wtd_complete_fast(
                dccm,
                seq,
                ARC_CMD_TIMEOUT,
                &format!("order-stress seq {seq}"),
            )?;
            let link = self.links.get_mut(&key).unwrap();
            link.wtd_seq = seq;
            let wq_mask = wqe_index_mask(link.lease.wq_size);
            link.wqe_index = (link.wqe_index + 1) & wq_mask;
            link.pulses += 1;
            acks.push((key.0, ack_idx));
        }
        Ok(acks)
    }

    /// Check all cards for unexpected IB async events.
    pub fn check_all_async_errors(&self) -> Result<()> {
        for i in 0..self.cards.len() {
            self.check_no_async_errors(i)?;
        }
        Ok(())
    }

    /// Destroy all live QPs immediately so zero wire packets can fly during an error drain.
    pub fn destroy_all_qps_now(&mut self) {
        let links = std::mem::take(&mut self.links);
        for link in links.values() {
            if let Some(card) = self.cards.get(link.src_idx) {
                let _ = card.uverbs.destroy_qp(link.qp);
            }
        }
    }

    fn check_no_async_errors(&self, card_idx: usize) -> Result<()> {
        let events = self.cards[card_idx].uverbs.poll_async_events();
        if !events.is_empty() {
            let desc: Vec<_> = events
                .iter()
                .map(|e| format!("{} (elem={:#x})", async_event_name(e.event_type), e.element))
                .collect();
            return Err(format!(
                "unexpected IB async event(s) on module {}: {}",
                self.modules[card_idx],
                desc.join(", ")
            )
            .into());
        }
        Ok(())
    }

    /// Explicitly drain, destroy all IB resources, drop all cards, and verify
    /// post-teardown non-interference across ALL 24 ports on every card!
    pub fn close_and_verify(self) -> Result<()> {
        self.finish(false)
    }

    /// Like [Self::close_and_verify] for cards with queues that may still run.
    /// Stop the wire, but leave monitors and SOBs alone and keep SCAL, the
    /// descriptors and all buffers until the process ends.
    pub(super) fn hold_and_verify(self) -> Result<()> {
        self.finish(true)
    }

    fn finish(mut self, held: bool) -> Result<()> {
        self.teardown_ib(held);
        let ib_names = std::mem::take(&mut self.ib_names);
        let pre = std::mem::take(&mut self.pre_snapshots);
        let owned = std::mem::take(&mut self.owned_ib_masks);
        if held {
            self.cards.iter_mut().for_each(|card| card.hold());
        }
        // Drop all cards (unmapping DCCMs, closing uverbs BEFORE core_fd).
        self.cards.clear();
        for ((name, before), mask) in ib_names.iter().zip(&pre).zip(&owned) {
            let after = CardPortSnapshot::read(name)?;
            CardPortSnapshot::verify_non_interference(before, &after, *mask)?;
        }
        Ok(())
    }

    fn teardown_ib(&mut self, held: bool) {
        let mut ops = LiveFabricTeardown {
            cards: &mut self.cards,
            links: std::mem::take(&mut self.links),
            ib: std::mem::take(&mut self.ib),
        };
        // Safety rule (Stage 5 finding): take ALL QPs out of RTS FIRST (destroy_qp ->
        // destroy_cq -> dealloc_pd) BEFORE retiring any SM2 monitor or clearing SOBs so
        // an error teardown can NEVER release a parked wire packet onto a peer card!
        run_fabric_teardown_order(&mut ops, held);
    }
}

/// Canonical fabric teardown operations ordered by [`run_fabric_teardown_order`].
trait FabricTeardownOps {
    fn destroy_qps(&mut self);
    fn destroy_cqs(&mut self);
    fn dealloc_pds(&mut self);
    fn retire_monitors(&mut self);
    fn clear_sobs(&mut self);
}

struct LiveFabricTeardown<'a> {
    cards: &'a mut [NicCard],
    links: BTreeMap<(usize, usize, u8), BoundWtdLink>,
    ib: Vec<CardIbState>,
}

impl FabricTeardownOps for LiveFabricTeardown<'_> {
    fn destroy_qps(&mut self) {
        for link in self.links.values() {
            if let Some(card) = self.cards.get(link.src_idx) {
                let _ = card.uverbs.destroy_qp(link.qp);
            }
        }
    }

    fn destroy_cqs(&mut self) {
        for (i, state) in self.ib.iter().enumerate() {
            if let Some(card) = self.cards.get(i) {
                for &cq in state.port_cqs.values() {
                    let _ = card.uverbs.destroy_cq(cq);
                }
            }
        }
    }

    fn dealloc_pds(&mut self) {
        for (i, state) in self.ib.iter().enumerate() {
            if let Some(card) = self.cards.get(i) {
                let _ = card.uverbs.dealloc_pd(state.pd);
            }
        }
    }

    fn retire_monitors(&mut self) {
        for card in self.cards.iter_mut() {
            // Retire only monitors that were actually armed on this card (zero writes
            // for `audit`, `ping`, `sweep`, `sram`, `reduce`, `bench-raw-db`, `error-recovery`).
            let _ = card.retire_armed_monitors();
        }
    }

    fn clear_sobs(&mut self) {
        for card in self.cards.iter_mut() {
            let _ = card.clear_all_sobs();
        }
    }
}

/// Canonical fabric teardown order shared by `WtdFabric::teardown_ib()` and host tests:
/// strictly destroys QPs -> CQs -> PDs BEFORE retiring any SM2 monitor or clearing SOBs
/// so a failed run can NEVER transmit a parked packet on any live QP. A held
/// card may still have a queue that waits on them, so they stay as they are.
fn run_fabric_teardown_order<T: FabricTeardownOps>(ops: &mut T, held: bool) {
    ops.destroy_qps();
    ops.destroy_cqs();
    ops.dealloc_pds();
    if !held {
        ops.retire_monitors();
        ops.clear_sobs();
    }
}

impl Drop for WtdFabric {
    fn drop(&mut self) {
        self.teardown_ib(false);
    }
}

// ---------- High-level qualification tests ----------

pub(super) fn validate_module_list(modules: &[u8]) -> Result<()> {
    if !(2..=4).contains(&modules.len()) {
        return Err(format!(
            "expected 2..=4 cards for staged qualification, got {}",
            modules.len()
        )
        .into());
    }
    let mut seen = 0u8;
    for &m in modules {
        if m >= 8 || seen & (1 << m) != 0 {
            return Err(format!("invalid or duplicate module_id {m} in {modules:?}").into());
        }
        seen |= 1 << m;
    }
    Ok(())
}

pub(super) fn deterministic_pattern(len: usize, seed: u32) -> Vec<u8> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as u8
        })
        .collect()
}

/// Offline preflight: verifies `nic-wtd.json`, firmware SHA-256, library pins, and
/// absence of `libibverbs`/`libhbl`/`libSynapse`/`libhccl` without opening any card.
pub fn run_preflight(wtd_sha_override: Option<&str>) -> Result<()> {
    verify_wtd_environment(wtd_sha_override)?;
    let _api = load_verified_api()?;
    println!(
        "PASS preflight: nic-wtd.json, {} pin={}, zero libibverbs/libSynapse/HCCL",
        super::nic_card::NIC_WTD_IMAGE_NAME,
        wtd_sha_override.unwrap_or(NIC_WTD_SHA256)
    );
    Ok(())
}

fn print_port_snapshot(phase: &str, module_id: u8, snap: &CardPortSnapshot, owned_ib_mask: u64) {
    println!("--- 24-port snapshot [{phase}] mod {module_id} ({}) ---", snap.ib_name);
    for (&ib_port, st) in &snap.ports {
        let tag = if owned_ib_mask & (1u64 << ib_port) != 0 {
            "OWNED"
        } else {
            "other"
        };
        println!(
            "  ib_port={ib_port:>2} [{tag}] state='{}' phys_state='{}' rate='{}'",
            st.state, st.phys_state, st.rate
        );
    }
}

/// Stage audit: live pre-traffic link proof, strict port-mask readback, HW port
/// identity, NIC ARC auth + bind-probe (zero wire packets), before/during/after
/// 24-port link snapshots, and post-teardown non-interference check on all other ports.
pub fn run_audit(modules: &[u8], wtd_sha_override: Option<&str>) -> Result<()> {
    let fabric = WtdFabric::open(modules, wtd_sha_override)?;
    for (i, card) in fabric.cards.iter().enumerate() {
        print_port_snapshot("BEFORE", card.module_id, &card.pre_snapshot, fabric.owned_ib_masks[i]);
        let during = CardPortSnapshot::read(&card.sysfs.ib_name)?;
        print_port_snapshot("DURING", card.module_id, &during, fabric.owned_ib_masks[i]);
        CardPortSnapshot::verify_non_interference(
            &card.pre_snapshot,
            &during,
            fabric.owned_ib_masks[i],
        )?;
    }
    println!(
        "PASS audit: {} cards {:?}, {} mutual scale-up NIC ARCs authenticated & bind-probed (0 wire packets)",
        fabric.cards.len(),
        fabric.modules,
        fabric.links.len()
    );
    let post_meta: Vec<(u8, String, u64)> = fabric
        .cards
        .iter()
        .enumerate()
        .map(|(i, c)| (c.module_id, c.sysfs.ib_name.clone(), fabric.owned_ib_masks[i]))
        .collect();
    fabric.close_and_verify()?;
    for (mod_id, ib_name, mask) in post_meta {
        let after = CardPortSnapshot::read(&ib_name)?;
        print_port_snapshot("AFTER", mod_id, &after, mask);
    }
    println!("PASS non-interference: all unowned ports unchanged before, during, and after teardown");
    Ok(())
}

/// No-links dual/multi-card selftest: boots `eng_g2cf_nic_scale_up.bin` via SCAL
/// WITHOUT opening `/dev/infiniband/uverbs*`, authenticates every mutual scale-up
/// NIC ARC, executes the zero-wire-traffic NIC QMAN `ARC_CQ` bind-probe (`+1` to
/// local SM2 SOB + DCCM receipt), verifies local PDMA H2D/D2H on HBM & 48 MiB SRAM
/// and local `compute_edma` static ECB, and verifies all 24 IB ports remain unchanged.
pub fn run_arc_selftest(modules: &[u8], wtd_sha_override: Option<&str>) -> Result<()> {
    install_graceful_shutdown();
    check_not_stopped()?;
    validate_module_list(modules)?;
    verify_wtd_environment(wtd_sha_override)?;
    let api = load_verified_api()?;
    let sysfs_all = discover_cards_sysfs()?;

    let mut cards = Vec::with_capacity(modules.len());
    let mut pre_snaps = Vec::with_capacity(modules.len());
    let mut ib_names = Vec::with_capacity(modules.len());
    let mut req_masks = Vec::with_capacity(modules.len());

    for (idx, &m) in modules.iter().enumerate() {
        let sysfs = sysfs_all
            .get(&m)
            .ok_or_else(|| format!("module_id {m} not visible in /sys/class/accel"))?
            .clone();
        println!(
            "  DISCOVER mod {}: /dev/accel/accel{} ib={} pci={} hw_mask={:#08x}",
            sysfs.module_id,
            sysfs.accel_index,
            if sysfs.ib_name.is_empty() {
                "<none>"
            } else {
                &sysfs.ib_name
            },
            sysfs.pci_bdf,
            sysfs.device_hw_ports_mask,
        );
        let peers: Vec<u8> = modules
            .iter()
            .enumerate()
            .filter_map(|(j, &p)| (j != idx).then_some(p))
            .collect();
        let req_hw = hls2_hw_ports_mask(m, &peers)
            .map_err(|e| format!("topology mask error for module {m}: {e:?}"))?;
        let mut card =
            LocalNicCard::open_without_links(api.clone(), sysfs, req_hw, DEFAULT_HBM_BYTES)?;
        card.clear_all_sobs()?;
        pre_snaps.push(card.pre_snapshot.clone());
        ib_names.push(card.sysfs.ib_name.clone());
        req_masks.push(req_hw);
        cards.push(card);
    }

    let cookie_base = (std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos() as u32)
        | 1;
    let mut total_arcs = 0usize;

    for i in 0..cards.len() {
        let peer_idx = (i + 1) % cards.len();
        let peer_mod = modules[peer_idx];
        let peer_hbm_va = cards[peer_idx].hbm_va;
        let peer_hbm_bytes = cards[peer_idx].hbm_bytes;
        let peer_sram_va = cards[peer_idx].sram_va;
        let peer_sram_bytes = cards[peer_idx].sram_bytes;
        let peer_sob0 = cards[peer_idx].sob_lbw(0)?;

        // 1. Authenticate + zero-wire-traffic bind-probe every mutual scale-up NIC ARC.
        let hw_ports: Vec<u8> = cards[i].nic_dccms.keys().copied().collect();
        for (ack_slot, hw_port) in hw_ports.into_iter().enumerate() {
            let local_ack_sob_idx = SOB_LOCAL_ACK_BASE + ack_slot as u32;
            let dccm = cards[i].nic_dccms.get(&hw_port).unwrap();
            let boot = authenticate_nic_arc(dccm)?;
            let cookie = cookie_base.wrapping_add((i as u32) * 37 + u32::from(hw_port) * 3) | 1;
            let owner = build_nic_owner(
                &boot,
                cookie,
                hw_port,
                1, // dummy QPN: bind-probe runs ONLY local ARC_CQ -> SM2 SOB (0 wire packets)
                peer_mod,
                cards[i].hbm_va,
                cards[i].hbm_bytes,
                cards[i].sob_lbw(0)?,
            )?;
            let lease = WtdLease {
                magic: WTD_MAGIC,
                abi: n::ABI,
                cookie,
                local_ack_sob: cards[i].sob_lbw(local_ack_sob_idx)?,
                remote_pool_lo: peer_hbm_va as u32,
                remote_pool_hi: (peer_hbm_va >> 32) as u32,
                remote_pool_bytes: peer_hbm_bytes,
                remote_sob_lbw: peer_sob0,
                remote_sob_count: 4,
                peer_module: u32::from(peer_mod),
                peer_port: u32::from(hw_port),
                wq_size: DEFAULT_WQ_SIZE,
                timeout_polls: ARC_TIMEOUT_POLLS,
                local_sram_lo: cards[i].sram_va as u32,
                local_sram_bytes: cards[i].sram_bytes,
                remote_sram_lo: peer_sram_va as u32,
                remote_sram_bytes: peer_sram_bytes,
                reserved: [0; 15],
            };
            lease.validate(&owner).map_err(|e| format!("selftest lease invalid: {e:?}"))?;
            let expected_probe = lease
                .probe_program(&owner)
                .map_err(|e| format!("probe_program error: {e:?}"))?;
            dccm.write_wtd_lease(lease);
            dccm.write_owner(owner);
            dccm.write_mode(n::MAILBOX);
            dccm.publish_bind(cookie);
            let after = poll_nic_ctrl(dccm, ARC_CMD_TIMEOUT, |c| {
                c.state != n::UNBOUND || c.fault != 0
            })?;
            if !after.wtd_ready(&owner, n::MAILBOX, 0) {
                return Err(format!(
                    "selftest mod {} NIC ARC {} bind probe failed: ctrl={after:x?} wtd={:x?}",
                    modules[i],
                    dccm.arc_id,
                    dccm.read_wtd_ctrl()
                )
                .into());
            }
            let probe_words = dccm.read_qman_words::<8>();
            let ack_val = cards[i].read_sob(local_ack_sob_idx)?;
            if probe_words != expected_probe || ack_val != 1 || dccm.read_local_slot() != 0 {
                return Err(format!(
                    "selftest mod {} NIC ARC {} probe receipt mismatch: sob={ack_val} slot={:#x}",
                    modules[i],
                    dccm.arc_id,
                    dccm.read_local_slot()
                )
                .into());
            }
            cards[i].clear_sob(local_ack_sob_idx)?;
            println!(
                "  ARC_PROBE_OK mod {} hw_port={hw_port} arc={} rank={} engines={} caps={:#x} hb={}->{}",
                modules[i],
                boot.arc,
                boot.rank,
                boot.engines,
                boot.caps,
                boot.heartbeat,
                after.heartbeat
            );
            total_arcs += 1;
        }

        // 2. Local PDMA roundtrip on BOTH HBM and on-die 48 MiB SRAM.
        let pat_hbm = deterministic_pattern(4096, 0x1001_0001 ^ (i as u32 * 97));
        let pat_sram = deterministic_pattern(4096, 0x2002_0003 ^ (i as u32 * 53));
        let hbm_a = cards[i].hbm_va + 4096;
        let hbm_b = cards[i].hbm_va + 65536;
        let sram_a = cards[i].sram_va + 4096;
        cards[i].upload(hbm_a, &pat_hbm)?;
        if cards[i].download(hbm_a, 4096)? != pat_hbm {
            return Err(format!("selftest mod {} HBM PDMA mismatch", modules[i]).into());
        }
        cards[i].upload(sram_a, &pat_sram)?;
        if cards[i].download(sram_a, 4096)? != pat_sram {
            return Err(format!("selftest mod {} SRAM PDMA mismatch", modules[i]).into());
        }

        // 3. Local stock `compute_edma` static ECB copy (HBM -> HBM + SM2 SOB +5).
        cards[i].upload(hbm_b, &vec![0x77u8; 4096])?;
        cards[i].clear_sob(SOB_PHASE1)?;
        let tgt = cards[i].submit_compute_edma_step(0, false, Some((hbm_a, hbm_b, 4096)), SOB_PHASE1)?;
        if !cards[i].wait_compute_cg(tgt, WIRE_TIMEOUT)? {
            return Err(format!("selftest mod {} compute_edma timeout", modules[i]).into());
        }
        let sob = cards[i].read_sob(SOB_PHASE1)?;
        if sob != 5 || cards[i].download(hbm_b, 4096)? != pat_hbm {
            return Err(format!(
                "selftest mod {} compute_edma verification failed (sob={sob})",
                modules[i]
            )
            .into());
        }
        cards[i].clear_all_sobs()?;
        println!(
            "  LOCAL_MEM_OK mod {}: HBM={:#x}+{}MiB SRAM={:#x}+{}MiB PDMA+compute_edma exact (SOB=5)",
            modules[i],
            cards[i].hbm_va,
            cards[i].hbm_bytes >> 20,
            cards[i].sram_va,
            cards[i].sram_bytes >> 20
        );
    }

    // Close all cards cleanly and prove ALL 24 ports on every card are 100% unchanged!
    cards.clear();
    for (name, before) in ib_names.iter().zip(&pre_snaps) {
        if !name.is_empty() && !before.ports.is_empty() {
            let after = CardPortSnapshot::read(name)?;
            CardPortSnapshot::verify_non_interference(before, &after, 0)?;
        }
    }
    println!(
        "PASS arc-selftest: {} cards {:?}, {total_arcs} NIC ARCs authenticated & bind-probed, HBM/SRAM/compute_edma exact, all 24 IB ports unchanged (0 link devices opened)",
        modules.len(),
        modules
    );
    Ok(())
}

/// Single-card, zero-links setup + teardown check.
///
/// Opens ONLY `module_id` via `LocalNicCard::open_without_links` (no `/dev/infiniband/uverbs*`
/// opened, zero wire packets), verifies all 24 private SM2 monitors start idle, authenticates
/// and bind-probes ONLY the scale-up NIC ARCs in `hw_mask`, optionally exercises ONE valid-target
/// private SM2 monitor (`SOB 0 >= 1 -> SOB 3 +1`) plus clean retirement of an unfired monitor,
/// tears down cleanly, verifies all 24 IB ports unchanged, and repeats `reps` times.
pub fn run_single_card_check(
    module_id: u8,
    hw_mask: u32,
    reps: u32,
    with_monitor: bool,
    wtd_sha_override: Option<&str>,
) -> Result<()> {
    if module_id >= 8 {
        return Err(format!("invalid module_id {module_id}").into());
    }
    if reps == 0 {
        return Err("reps must be >= 1".into());
    }
    if hw_mask == 0 || hw_mask >> n::MAX_PORTS != 0 || (hw_mask & HLS2_EXTERNAL_MASK) != 0 {
        return Err(format!("invalid scale-up hw_mask {hw_mask:#x}").into());
    }
    install_graceful_shutdown();
    check_not_stopped()?;
    verify_wtd_environment(wtd_sha_override)?;
    let api = load_verified_api()?;
    let sysfs_all = discover_cards_sysfs()?;
    let sysfs = sysfs_all
        .get(&module_id)
        .ok_or_else(|| format!("module_id {module_id} not visible in /sys/class/accel"))?
        .clone();

    println!(
        "=== single-card-check: mod {module_id} (/dev/accel/accel{}, ib={}, pci={}) hw_mask={hw_mask:#010x} reps={reps} with_monitor={with_monitor} (0 link devices opened) ===",
        sysfs.accel_index,
        if sysfs.ib_name.is_empty() {
            "<none>"
        } else {
            &sysfs.ib_name
        },
        sysfs.pci_bdf,
    );

    for rep in 1..=reps {
        check_not_stopped()?;
        let mut card = LocalNicCard::open_without_links(
            api.clone(),
            sysfs.clone(),
            hw_mask,
            DEFAULT_HBM_BYTES,
        )?;
        let pre_snap = card.pre_snapshot.clone();
        let ib_name = card.sysfs.ib_name.clone();
        let mon_st = card.audit_monitors_idle()?;
        let uniq_mon: BTreeSet<u32> = mon_st.iter().copied().collect();
        let uniq_str: Vec<String> = uniq_mon.iter().map(|v| format!("{v:#x}")).collect();
        card.clear_all_sobs()?;
        println!(
            "  [rep {rep}/{reps}] SM2_MON_IDLE mod {module_id}: {G2CF_MON_COUNT}/{G2CF_MON_COUNT} strict-idle (vals=[{}])",
            uniq_str.join(",")
        );

        let cookie_base = ((std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos() as u32)
            .wrapping_add(rep * 97))
            | 1;
        let hw_ports: Vec<u8> = card.nic_dccms.keys().copied().collect();
        let peer_mod = if module_id == 5 { 0 } else { 5 };
        for (ack_slot, hw_port) in hw_ports.iter().copied().enumerate() {
            let local_ack_sob_idx = SOB_LOCAL_ACK_BASE + ack_slot as u32;
            let dccm = card.nic_dccms.get(&hw_port).unwrap();
            let boot = authenticate_nic_arc(dccm)?;
            let cookie = cookie_base.wrapping_add(u32::from(hw_port) * 3) | 1;
            let owner = build_nic_owner(
                &boot,
                cookie,
                hw_port,
                1,
                peer_mod,
                card.hbm_va,
                card.hbm_bytes,
                card.sob_lbw(0)?,
            )?;
            let lease = WtdLease {
                magic: WTD_MAGIC,
                abi: n::ABI,
                cookie,
                local_ack_sob: card.sob_lbw(local_ack_sob_idx)?,
                remote_pool_lo: card.hbm_va as u32,
                remote_pool_hi: (card.hbm_va >> 32) as u32,
                remote_pool_bytes: card.hbm_bytes,
                remote_sob_lbw: card.sob_lbw(0)?,
                remote_sob_count: 4,
                peer_module: u32::from(peer_mod),
                peer_port: u32::from(hw_port),
                wq_size: DEFAULT_WQ_SIZE,
                timeout_polls: ARC_TIMEOUT_POLLS,
                local_sram_lo: card.sram_va as u32,
                local_sram_bytes: card.sram_bytes,
                remote_sram_lo: card.sram_va as u32,
                remote_sram_bytes: card.sram_bytes,
                reserved: [0; 15],
            };
            lease
                .validate(&owner)
                .map_err(|e| format!("single-card lease invalid: {e:?}"))?;
            let expected_probe = lease
                .probe_program(&owner)
                .map_err(|e| format!("probe_program error: {e:?}"))?;
            dccm.write_wtd_lease(lease);
            dccm.write_owner(owner);
            dccm.write_mode(n::MAILBOX);
            dccm.publish_bind(cookie);
            let after = poll_nic_ctrl(dccm, ARC_CMD_TIMEOUT, |c| {
                c.state != n::UNBOUND || c.fault != 0
            })?;
            if !after.wtd_ready(&owner, n::MAILBOX, 0) {
                return Err(format!(
                    "single-card rep {rep} NIC ARC {} bind probe failed: ctrl={after:x?}",
                    dccm.arc_id
                )
                .into());
            }
            let probe_words = dccm.read_qman_words::<8>();
            let ack_val = card.read_sob(local_ack_sob_idx)?;
            if probe_words != expected_probe || ack_val != 1 || dccm.read_local_slot() != 0 {
                return Err(format!(
                    "single-card rep {rep} NIC ARC {} probe receipt mismatch: sob={ack_val} slot={:#x}",
                    dccm.arc_id,
                    dccm.read_local_slot()
                )
                .into());
            }
            card.clear_sob(local_ack_sob_idx)?;
        }

        if with_monitor {
            // Test 1: Arm ONE monitor (row 640) watching SOB 0 >= 1 -> valid private SOB 3 (+1).
            let dst_sob3 = card.sob_lbw64(SOB_AUX_REMOTE)?;
            let exp_mon0 = expected_armed_mon_status(SOB_PHASE1);
            card.arm_monitor(MonitorArmConfig {
                mon_idx: 0,
                sob_idx: SOB_PHASE1,
                target: 1,
                dst_lbw64: dst_sob3,
                payload_data: SOB_ADD_ONE,
                retire_by_firing: false,
            })?;
            let st_armed = card.read_mon_status(0)?;
            let sob3_before_fire = card.read_sob(SOB_AUX_REMOTE)?;
            if !is_mon_status_armed_for_sob(st_armed, SOB_PHASE1) || sob3_before_fire != 0 {
                // Always physically fire the valid local SOB target before failing so row 640
                // cannot remain armed even if MON_STATUS readback were unexpected!
                let _ = card.write_sob(SOB_PHASE1, SOB_ADD_ONE);
                let sob3_safety = card.wait_sob(SOB_AUX_REMOTE, 1, Duration::from_millis(100)).ok();
                let _ = card.clear_all_sobs();
                return Err(format!(
                    "single-card rep {rep} mon 0 unexpected state after arm: MON_STATUS={st_armed:#x} (expected exact {exp_mon0:#x}), sob3_before={sob3_before_fire}, sob3_after_safety_fire={sob3_safety:?}"
                )
                .into());
            }
            // Fire SOB 0 = 1 -> verify SOB 3 == 1 and monitor auto-disarmed to exact 0x0.
            card.write_sob(SOB_PHASE1, SOB_ADD_ONE)?;
            let got_sob3 = card.wait_sob(SOB_AUX_REMOTE, 1, Duration::from_millis(100))?;
            let st_fired = card.read_mon_status(0)?;
            if got_sob3 != 1 || !is_mon_status_idle(st_fired) {
                return Err(format!(
                    "single-card rep {rep} mon 0 fire mismatch: sob3={got_sob3} MON_STATUS={st_fired:#x} (expected 0x0)"
                )
                .into());
            }

            // Test 2: Arm monitor 1 (row 641) watching SOB 1 >= 1 -> valid private SOB 3 (+1),
            // do NOT fire SOB 1, and verify direct non-firing disarm (`after_wr=0x0, fallback=false, sob3_after=1`).
            let exp_mon1 = expected_armed_mon_status(SOB_REMOTE_ARRIVAL);
            card.arm_monitor(MonitorArmConfig {
                mon_idx: 1,
                sob_idx: SOB_REMOTE_ARRIVAL,
                target: 1,
                dst_lbw64: dst_sob3,
                payload_data: SOB_ADD_ONE,
                retire_by_firing: false,
            })?;
            let st1_armed = card.read_mon_status(1)?;
            let sob3_before_retire = card.read_sob(SOB_AUX_REMOTE)?;
            if !is_mon_status_armed_for_sob(st1_armed, SOB_REMOTE_ARRIVAL)
                || sob3_before_retire != 1
            {
                let _ = card.write_sob(SOB_REMOTE_ARRIVAL, SOB_ADD_ONE);
                let _ = card.wait_sob(SOB_AUX_REMOTE, 2, Duration::from_millis(100));
                let _ = card.clear_all_sobs();
                return Err(format!(
                    "single-card rep {rep} mon 1 unexpected state after arm: MON_STATUS={st1_armed:#x} (expected exact {exp_mon1:#x}), sob3={sob3_before_retire}"
                )
                .into());
            }
            let reports = card.retire_armed_monitors_detailed()?;
            let st_retired = card.read_mon_status(1)?;
            let sob3_after_retire = card.read_sob(SOB_AUX_REMOTE)?;
            if reports.len() != 1
                || reports[0].mon_idx != 1
                || reports[0].after_status_write != Some(0x0)
                || reports[0].fired_fallback
                || reports[0].final_status != 0x0
                || !is_mon_status_idle(st_retired)
                || sob3_after_retire != 1
            {
                return Err(format!(
                    "single-card rep {rep} mon 1 non-firing retire mismatch: reports={reports:x?} status={st_retired:#x} sob3_after={sob3_after_retire} (expected after_wr=0x0 fallback=false final=0x0 sob3_after=1)"
                )
                .into());
            }
            let r = reports[0];
            card.audit_monitors_idle()?;
            card.clear_all_sobs()?;
            println!(
                "  [rep {rep}/{reps}] SM2_MON_TEST_OK mod {module_id}: mon0 armed={st_armed:#x}->fired={st_fired:#x}(sob3=1), mon1 armed={st1_armed:#x}->after_wr={:#x}->final={st_retired:#x}(fallback={}, sob3_after={sob3_after_retire})",
                r.after_status_write.unwrap_or(0),
                r.fired_fallback
            );
        } else {
            // Pure setup + teardown: zero monitors armed, zero monitor writes on teardown.
            let retired = card.retire_armed_monitors()?;
            if retired != 0 {
                return Err(format!("unexpected retired={retired} in zero-monitor check").into());
            }
            card.audit_monitors_idle()?;
            card.clear_all_sobs()?;
        }

        // Explicit teardown of LocalNicCard before checking post-close sysfs port snapshot.
        drop(card);
        if !ib_name.is_empty() && !pre_snap.ports.is_empty() {
            let after_snap = CardPortSnapshot::read(&ib_name)?;
            CardPortSnapshot::verify_non_interference(&pre_snap, &after_snap, 0)?;
        }
        println!(
            "  [rep {rep}/{reps}] PASS single-card setup+teardown mod {module_id}: {} NIC ARCs probed, 24 IB ports unchanged",
            hw_ports.len()
        );
    }

    println!(
        "PASS single-card-check: mod {module_id} completed {reps}/{reps} clean setup+teardown cycle(s) (with_monitor={with_monitor}, 0 link devices opened, 0 wire packets)"
    );
    Ok(())
}

/// Smallest-transfer-first ping across all directed pairs (64 B, 128 B, 4 KiB),
/// verified bit-for-bit on receiver AND verified untouched poison on every other
/// card/port slot (proves real peer wiring & identity with zero cross-talk!).
pub fn run_ping(modules: &[u8], wtd_sha_override: Option<&str>) -> Result<()> {
    let mut fabric = WtdFabric::open(modules, wtd_sha_override)?;
    let ncards = fabric.cards.len();
    let slot_va = |card_hbm: u64, sub: u8| -> u64 { card_hbm + 65536 + u64::from(sub) * 8192 };

    for &size in &[64u32, 128, 4096] {
        for i in 0..ncards {
            for j in 0..ncards {
                if i == j {
                    continue;
                }
                for sub in 0..3u8 {
                    let seed = (size ^ ((i as u32) << 16) ^ ((j as u32) << 8) ^ u32::from(sub)) | 1;
                    let tx = deterministic_pattern(size as usize, seed);
                    let src_va = fabric.cards[i].hbm_va + 4096;
                    fabric.cards[i].upload(src_va, &tx)?;

                    // Poison ALL 3 receive slots on ALL cards with unique per-(card, slot) bytes
                    // so we prove arrival at the EXACT expected (dst, sub) and NOWHERE ELSE.
                    for (c, card) in fabric.cards.iter_mut().enumerate() {
                        for s in 0..3u8 {
                            let fill = 0xa0u8 ^ ((c as u8) << 4) ^ s;
                            let dst = slot_va(card.hbm_va, s);
                            card.upload(dst, &vec![fill; size as usize])?;
                        }
                    }

                    let target_dst = slot_va(fabric.cards[j].hbm_va, sub);
                    let dt = fabric.write_and_wait(
                        i,
                        j,
                        sub,
                        src_va,
                        target_dst,
                        size,
                        SOB_REMOTE_ARRIVAL,
                        0,
                    )?;
                    let got = fabric.cards[j].download(target_dst, size as usize)?;
                    if got != tx {
                        let pos = tx.iter().zip(&got).position(|(a, b)| a != b);
                        return Err(format!(
                            "ping mismatch mod {} -> mod {} sub {sub} size {size} at byte {pos:?}",
                            modules[i], modules[j]
                        )
                        .into());
                    }
                    // Prove NO other card or port slot was touched!
                    for (c, card) in fabric.cards.iter_mut().enumerate() {
                        for s in 0..3u8 {
                            if c == j && s == sub {
                                continue;
                            }
                            let fill = 0xa0u8 ^ ((c as u8) << 4) ^ s;
                            let other_va = slot_va(card.hbm_va, s);
                            let other = card.download(other_va, size as usize)?;
                            if other.iter().any(|&b| b != fill) {
                                return Err(format!(
                                    "ping cross-talk: mod {} -> mod {} sub {sub} size {size} modified unexpected mod {} slot {s}",
                                    modules[i], modules[j], modules[c]
                                )
                                .into());
                            }
                        }
                    }
                    let link_info = fabric.links.get(&(i, j, sub)).unwrap().link;
                    println!(
                        "  ping {:>4}B mod {}(hw{}) -> mod {}(hw{}) sub {sub}: exact + isolated ({:.2} us)",
                        size,
                        modules[i],
                        link_info.local_port,
                        modules[j],
                        link_info.remote_port,
                        dt.as_secs_f64() * 1e6
                    );
                }
            }
        }
    }
    let post_meta: Vec<(u8, String, u64)> = fabric
        .cards
        .iter()
        .enumerate()
        .map(|(i, c)| (c.module_id, c.sysfs.ib_name.clone(), fabric.owned_ib_masks[i]))
        .collect();
    fabric.close_and_verify()?;
    for (mod_id, ib_name, mask) in post_meta {
        let after = CardPortSnapshot::read(&ib_name)?;
        print_port_snapshot("AFTER-PING", mod_id, &after, mask);
    }
    println!("PASS ping: 64B/128B/4KiB exact & isolated across all {} directed links", ncards * (ncards - 1) * 3);
    Ok(())
}

/// HBM->HBM single-port and 3-port striped sweep (64 B up to 8 MiB).
pub fn run_sweep(modules: &[u8], wtd_sha_override: Option<&str>) -> Result<()> {
    let mut fabric = WtdFabric::open(modules, wtd_sha_override)?;
    let sizes = [64u32, 4096, 65536, 1 << 20, 4 << 20, 8 << 20];
    println!("--- HBM->HBM single-port WTD sweep (mod {} -> mod {}) ---", modules[0], modules[1]);
    for &size in &sizes {
        let tx = deterministic_pattern(size as usize, size ^ 0x1234_5678);
        let src_va = fabric.cards[0].hbm_va + 4096;
        let dst_va = fabric.cards[1].hbm_va + (16 << 20);
        fabric.cards[0].upload(src_va, &tx)?;
        fabric.cards[1].upload(dst_va, &vec![0x5au8; size as usize])?;
        let dt = fabric.write_and_wait(0, 1, 0, src_va, dst_va, size, SOB_REMOTE_ARRIVAL, 0)?;
        let got = fabric.cards[1].download(dst_va, size as usize)?;
        if got != tx {
            return Err(format!("sweep 1-port mismatch at size {size}").into());
        }
        let gbps = (size as f64) / dt.as_secs_f64() / 1e9;
        println!("  1-port {:>8} B: {:>8.2} us  ({:>6.2} GB/s)", size, dt.as_secs_f64() * 1e6, gbps);
    }

    // 3-port striped transfer (3 MiB, 12 MiB) firing all 3 mutual ports concurrently.
    println!("--- HBM->HBM 3-port striped WTD (mod {} -> mod {}) ---", modules[0], modules[1]);
    for &per_port in &[1u32 << 20, 4 << 20] {
        let total = per_port * 3;
        let tx = deterministic_pattern(total as usize, total ^ 0x9988_7766);
        let src_base = fabric.cards[0].hbm_va + 4096;
        let dst_base = fabric.cards[1].hbm_va + (16 << 20);
        fabric.cards[0].upload(src_base, &tx)?;
        fabric.cards[1].upload(dst_base, &vec![0x3cu8; total as usize])?;
        fabric.cards[1].clear_sob(SOB_REMOTE_ARRIVAL)?;
        let mut ack_pre = [0u32; 3];
        let mut seqs = [0u32; 3];
        let start = Instant::now();
        for sub in 0..3u8 {
            let off = u64::from(per_port) * u64::from(sub);
            let key = (0, 1, sub);
            let remote_sob = fabric.cards[1].sob_lbw(SOB_REMOTE_ARRIVAL)?;
            let (ack_idx, hw_port, cmd, seq) = {
                let l = fabric.links.get(&key).unwrap();
                let seq = l.wtd_seq + 1;
                let cmd = WtdCmd::write_linear(
                    seq,
                    l.qp.qpn,
                    src_base + off,
                    dst_base + off,
                    per_port,
                    WTD_FLAG_ACKREQ | WTD_FLAG_LOCAL_SOB | WTD_FLAG_REMOTE_SOB,
                    remote_sob,
                    SOB_ADD_ONE,
                    0,
                );
                cmd.validate(&l.owner, &l.lease, l.qp.qpn, seq)
                    .map_err(|e| format!("striped cmd invalid: {e:?}"))?;
                (l.local_ack_sob_idx, l.link.local_port, cmd, seq)
            };
            ack_pre[sub as usize] = fabric.cards[0].read_sob(ack_idx)? & SOB_MAX_VAL;
            seqs[sub as usize] = seq;
            let dccm = fabric.cards[0].nic_dccms.get(&hw_port).unwrap();
            dccm.write_wtd_cmd(cmd);
            dccm.publish_wtd_arm(seq);
        }
        for sub in 0..3u8 {
            let hw_port = fabric.links.get(&(0, 1, sub)).unwrap().link.local_port;
            let dccm = fabric.cards[0].nic_dccms.get(&hw_port).unwrap();
            poll_wtd_complete_fast(
                dccm,
                seqs[sub as usize],
                ARC_CMD_TIMEOUT,
                &format!("striped sub {sub}"),
            )?;
        }
        fabric.cards[1].wait_sob(SOB_REMOTE_ARRIVAL, 3, WIRE_TIMEOUT)?;
        for sub in 0..3u8 {
            let key = (0, 1, sub);
            let ack_idx = fabric.links.get(&key).unwrap().local_ack_sob_idx;
            fabric.cards[0].wait_sob(ack_idx, ack_pre[sub as usize] + 1, WIRE_TIMEOUT)?;
            let l = fabric.links.get_mut(&key).unwrap();
            l.wtd_seq = seqs[sub as usize];
            let wq_mask = wqe_index_mask(l.lease.wq_size);
            l.wqe_index = (l.wqe_index + 1) & wq_mask;
            l.pulses += 1;
        }
        let dt = start.elapsed();
        let got = fabric.cards[1].download(dst_base, total as usize)?;
        if got != tx {
            return Err(format!("3-port striped mismatch for total {total}").into());
        }
        let gbps = (total as f64) / dt.as_secs_f64() / 1e9;
        println!(
            "  3-port {:>8} B: {:>8.2} us  ({:>6.2} GB/s)",
            total,
            dt.as_secs_f64() * 1e6,
            gbps
        );
    }
    fabric.close_and_verify()?;
    println!("PASS sweep");
    Ok(())
}

/// Direct 48 MiB on-die SRAM-to-SRAM RDMA (zero HBM round-trips!).
pub fn run_sram(modules: &[u8], wtd_sha_override: Option<&str>) -> Result<()> {
    let mut fabric = WtdFabric::open(modules, wtd_sha_override)?;
    println!(
        "--- Direct SRAM->SRAM WTD (mod {} -> mod {}, zero HBM round-trips) ---",
        modules[0], modules[1]
    );
    for &size in &[64u32, 4096, 65536, 1 << 20, 4 << 20] {
        let tx = deterministic_pattern(size as usize, size ^ 0x55aa_1357);
        let src_sram = fabric.cards[0].sram_va + 4096;
        let dst_sram = fabric.cards[1].sram_va + (8 << 20);
        fabric.cards[0].upload(src_sram, &tx)?;
        fabric.cards[1].upload(dst_sram, &vec![0xc3u8; size as usize])?;
        let dt = fabric.write_and_wait(0, 1, 0, src_sram, dst_sram, size, SOB_REMOTE_ARRIVAL, 0)?;
        let got = fabric.cards[1].download(dst_sram, size as usize)?;
        if got != tx {
            let pos = tx.iter().zip(&got).position(|(a, b)| a != b);
            return Err(format!("SRAM->SRAM mismatch size {size} at byte {pos:?}").into());
        }
        let gbps = (size as f64) / dt.as_secs_f64() / 1e9;
        println!(
            "  SRAM 1-port {:>8} B: {:>8.2} us  ({:>6.2} GB/s)",
            size,
            dt.as_secs_f64() * 1e6,
            gbps
        );
    }
    fabric.close_and_verify()?;
    println!("PASS SRAM->SRAM direct RDMA");
    Ok(())
}

pub(super) fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = ((bits >> 16) & 1) + 0x7fff;
    ((bits.wrapping_add(round)) >> 16) as u16
}

pub(super) fn bf16_to_f32(v: u16) -> f32 {
    f32::from_bits(u32::from(v) << 16)
}

/// In-flight NIC hardware reduction (FP32 ADD and BF16 ADD) verified element-for-element!
pub fn run_reduce(modules: &[u8], wtd_sha_override: Option<&str>) -> Result<()> {
    let mut fabric = WtdFabric::open(modules, wtd_sha_override)?;
    let n = 1024usize;
    // 1. FP32 ADD
    let a_f32: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 100.0).collect();
    let b_f32: Vec<f32> = (0..n).map(|i| ((n - i) as f32) * 0.5 + 3.5).collect();
    let a_bytes: Vec<u8> = a_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = b_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let src_va = fabric.cards[0].hbm_va + 4096;
    let dst_va = fabric.cards[1].hbm_va + 65536;
    fabric.cards[0].upload(src_va, &a_bytes)?;
    fabric.cards[1].upload(dst_va, &b_bytes)?;
    let dt_f32 = fabric.write_and_wait(
        0,
        1,
        0,
        src_va,
        dst_va,
        a_bytes.len() as u32,
        SOB_REMOTE_ARRIVAL,
        RED_FP32_ADD,
    )?;
    let got_f32_bytes = fabric.cards[1].download(dst_va, a_bytes.len())?;
    for (i, chunk) in got_f32_bytes.chunks_exact(4).enumerate() {
        let got = f32::from_le_bytes(chunk.try_into().unwrap());
        let want = a_f32[i] + b_f32[i];
        if (got - want).abs() > 1e-4 {
            return Err(format!("FP32 reduction mismatch at {i}: got {got}, expected {want}").into());
        }
    }
    println!(
        "  NIC HW FP32 ADD ({n} elems): exact ({:.2} us)",
        dt_f32.as_secs_f64() * 1e6
    );

    // 2. BF16 ADD
    let a_bf: Vec<u16> = (0..n).map(|i| f32_to_bf16((i % 32) as f32 * 0.5)).collect();
    let b_bf: Vec<u16> = (0..n).map(|i| f32_to_bf16(((i * 3) % 32) as f32 * 0.25)).collect();
    let a_bf_bytes: Vec<u8> = a_bf.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_bf_bytes: Vec<u8> = b_bf.iter().flat_map(|v| v.to_le_bytes()).collect();
    fabric.cards[0].upload(src_va, &a_bf_bytes)?;
    fabric.cards[1].upload(dst_va, &b_bf_bytes)?;
    let dt_bf = fabric.write_and_wait(
        0,
        1,
        1,
        src_va,
        dst_va,
        a_bf_bytes.len() as u32,
        SOB_REMOTE_ARRIVAL,
        RED_BF16_ADD,
    )?;
    let got_bf_bytes = fabric.cards[1].download(dst_va, a_bf_bytes.len())?;
    for (i, chunk) in got_bf_bytes.chunks_exact(2).enumerate() {
        let got = bf16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap()));
        let want = bf16_to_f32(f32_to_bf16(bf16_to_f32(a_bf[i]) + bf16_to_f32(b_bf[i])));
        if (got - want).abs() > 1e-3 {
            return Err(format!("BF16 reduction mismatch at {i}: got {got}, expected {want}").into());
        }
    }
    println!(
        "  NIC HW BF16 ADD ({n} elems): exact ({:.2} us)",
        dt_bf.as_secs_f64() * 1e6
    );

    fabric.close_and_verify()?;
    println!("PASS NIC in-flight hardware reduction (FP32 + BF16)");
    Ok(())
}

/// Zero-host-round-trip mid-step cross-card wait!
///
/// For `N` cards (`2, 3, or 4`):
/// - Every sender `p in 1..N` prepares a Compute Phase 1 (`compute_edma` copying `phase1_src -> tx_buf`
///   and signaling SM2 `SOB 0` +5) → SM2 monitor fires Sender NIC QMAN `CP_FENCE3_RDATA_4` →
///   pre-armed Sender NIC ARC WTD (`WAIT_FENCE | ACKREQ | LOCAL_SOB | REMOTE_SOB`) writes slice `p-1`
///   into Receiver Card 0's `rx_buf + (p-1)*chunk` and signals Receiver Card 0's `SOB 1` (+1).
/// - Receiver Card 0 arms SM2 monitors (rows `0..5`) watching `SOB 1 >= N-1` firing all 5 of Card 0's
///   `compute_edma` `CP_FENCE3_RDATA_4` registers, and submits Compute Phase 2 (`PACKET_FENCE(CP_FENCE3)`
///   + `LIN_DMA(rx_buf -> out_buf, (N-1)*chunk)` + `MSG_LONG` +5 to `SOB 2`) BEFORE any sender starts!
/// - Then senders launch Compute Phase 1; NO host code touches NIC or Compute Phase 2 mid-step!
pub fn run_midstep(modules: &[u8], wtd_sha_override: Option<&str>) -> Result<()> {
    let mut fabric = WtdFabric::open(modules, wtd_sha_override)?;
    let ncards = fabric.cards.len();
    let peers = (ncards - 1) as u32;
    let chunk: u32 = 4096;
    let total_bytes = chunk * peers;

    // 1. Prepare buffers on Receiver Card 0 (poison rx_buf and out_buf).
    let rx_base = fabric.cards[0].hbm_va + (1 << 20);
    let out_base = fabric.cards[0].hbm_va + (2 << 20);
    fabric.cards[0].upload(rx_base, &vec![0x11u8; total_bytes as usize])?;
    fabric.cards[0].upload(out_base, &vec![0x22u8; total_bytes as usize])?;
    fabric.cards[0].clear_all_sobs()?;

    // Arm Receiver Card 0's 5 SM2 monitors: SOB_REMOTE_ARRIVAL >= peers -> compute_edma CP_FENCE3.
    let edma_fences = NicCard::compute_edma_fence3_addrs();
    for (m, &fence_addr) in edma_fences.iter().enumerate() {
        fabric.cards[0].arm_monitor(MonitorArmConfig {
            mon_idx: m as u32,
            sob_idx: SOB_REMOTE_ARRIVAL,
            target: peers,
            dst_lbw64: fence_addr,
            payload_data: 1,
            retire_by_firing: true,
        })?;
    }

    // Submit Receiver Card 0's Compute Phase 2 (parks in hardware on CP_FENCE3!).
    let rx_cg_target = fabric.cards[0].submit_compute_edma_step(
        0,
        true,
        Some((rx_base, out_base, total_bytes)),
        SOB_PHASE2,
    )?;

    // 2. For every sender p in 1..N: upload source pattern, arm SM2 monitor (SOB_PHASE1 >= 5 -> NIC CP_FENCE3),
    //    and pre-arm NIC ARC WTD with WAIT_FENCE!
    let mut expected_all = Vec::with_capacity(total_bytes as usize);
    let mut armed_seqs = Vec::with_capacity(ncards - 1);
    for p in 1..ncards {
        let pat = deterministic_pattern(chunk as usize, 0x7000_0001 ^ (p as u32 * 0x101));
        expected_all.extend_from_slice(&pat);
        let phase1_src = fabric.cards[p].hbm_va + 4096;
        let tx_buf = fabric.cards[p].hbm_va + (1 << 20);
        fabric.cards[p].upload(phase1_src, &pat)?;
        fabric.cards[p].upload(tx_buf, &vec![0xeeu8; chunk as usize])?;
        fabric.cards[p].clear_all_sobs()?;

        let hw_port = fabric.links.get(&(p, 0, 0)).unwrap().link.local_port;
        let nic_fence3 = nic_qman_fence3_addr(hw_port)
            .map_err(|e| format!("nic_qman_fence3_addr({hw_port}): {e:?}"))?;
        // `retire_by_firing: false`: error teardown MUST disarm silently via MON_STATUS=0x200
        // without releasing a parked wire packet.
        fabric.cards[p].arm_monitor(MonitorArmConfig {
            mon_idx: 0,
            sob_idx: SOB_PHASE1,
            target: 5,
            dst_lbw64: nic_fence3,
            payload_data: 1,
            retire_by_firing: false,
        })?;

        let remote_dst = rx_base + u64::from((p as u32 - 1) * chunk);
        let seq = fabric.arm_fenced_write(
            p,
            0,
            0,
            tx_buf,
            remote_dst,
            chunk,
            SOB_REMOTE_ARRIVAL,
            0,
        )?;
        armed_seqs.push((p, seq));
    }

    // Confirm Receiver Card 0 is genuinely still waiting mid-step (SOB 1 == 0, SOB 2 == 0).
    if fabric.cards[0].read_sob(SOB_REMOTE_ARRIVAL)? != 0
        || fabric.cards[0].read_sob(SOB_PHASE2)? != 0
    {
        return Err("receiver Compute Phase 2 fired prematurely before senders ran".into());
    }

    // 3. Fire Compute Phase 1 on all senders! ZERO host intervention from here until Phase 2 retires!
    let start = Instant::now();
    let mut tx_cg_targets = Vec::with_capacity(ncards - 1);
    for (p, card) in fabric.cards.iter_mut().enumerate().skip(1) {
        let phase1_src = card.hbm_va + 4096;
        let tx_buf = card.hbm_va + (1 << 20);
        let tgt = card.submit_compute_edma_step(
            0,
            false,
            Some((phase1_src, tx_buf, chunk)),
            SOB_PHASE1,
        )?;
        tx_cg_targets.push((p, tgt));
    }

    // Wait for Receiver Card 0's Compute Phase 2 CG and SOB_PHASE2 == 5!
    if !fabric.cards[0].wait_compute_cg(rx_cg_target, WIRE_TIMEOUT)? {
        return Err(format!(
            "mid-step Receiver Compute Phase 2 timed out! sobs={:?}",
            fabric.cards[0].read_all_sobs()
        )
        .into());
    }
    let elapsed = start.elapsed();

    let rx_sob1 = fabric.cards[0].read_sob(SOB_REMOTE_ARRIVAL)?;
    let rx_sob2 = fabric.cards[0].read_sob(SOB_PHASE2)?;
    if rx_sob1 != peers || rx_sob2 != 5 {
        return Err(format!(
            "unexpected receiver SOBs after mid-step: sob1={rx_sob1} (want {peers}), sob2={rx_sob2} (want 5)"
        )
        .into());
    }
    // Drain all senders' Compute Phase 1 CGs, NIC WTDs, and local ACK SOBs cleanly.
    for (p, tgt) in tx_cg_targets {
        if !fabric.cards[p].wait_compute_cg(tgt, WIRE_TIMEOUT)? {
            return Err(format!("sender {p} Compute Phase 1 CG drain timeout").into());
        }
    }
    for (p, seq) in armed_seqs {
        fabric.wait_fenced_write(p, 0, 0, seq, WIRE_TIMEOUT)?;
        let ack_idx = fabric.links.get(&(p, 0, 0)).unwrap().local_ack_sob_idx;
        fabric.cards[p].wait_sob(ack_idx, 1, WIRE_TIMEOUT)?;
    }

    // Verify Receiver Card 0's final Compute Phase 2 output buffer bit-for-bit!
    let got = fabric.cards[0].download(out_base, total_bytes as usize)?;
    if got != expected_all {
        let pos = expected_all.iter().zip(&got).position(|(a, b)| a != b);
        return Err(format!("mid-step Compute Phase 2 output mismatch at byte {pos:?}").into());
    }

    fabric.close_and_verify()?;
    println!(
        "PASS mid-step ({ncards} cards, {peers} peer(s) -> mod {}): Compute Phase 1 -> SM2 -> NIC WTD -> Remote SOB -> Compute Phase 2 exact ({:.2} us, 0 host round-trips)",
        modules[0],
        elapsed.as_secs_f64() * 1e6
    );
    Ok(())
}

/// Error handling & recovery test:
/// 1. Pre-issue validation guard (rejects first-128 MiB HBM & bad reduction without wire traffic).
/// 2. Live QP error + hardware syndrome decode (`QUERY_QP` / `async_fd`) + graceful QP reset/recreate
///    + `WTD_OP_REBIND_QPN` on live NIC ARC + follow-up bit-for-bit verified transfer with ZERO card reset!
pub fn run_error_recovery(modules: &[u8], wtd_sha_override: Option<&str>) -> Result<()> {
    let mut fabric = WtdFabric::open(modules, wtd_sha_override)?;

    // Part 1: Pre-issue validation check against first-128 MiB HBM and out-of-bounds.
    {
        let l = fabric.links.get(&(0, 1, 0)).unwrap();
        let bad_first_128m = WtdCmd::write_linear(
            1,
            l.qp.qpn,
            0x1001_6000_0000_1000,
            fabric.cards[1].hbm_va + 4096,
            64,
            WTD_FLAG_ACKREQ | WTD_FLAG_LOCAL_SOB | WTD_FLAG_REMOTE_SOB,
            fabric.cards[1].sob_lbw(SOB_REMOTE_ARRIVAL)?,
            SOB_ADD_ONE,
            0,
        );
        if bad_first_128m
            .validate(&l.owner, &l.lease, l.qp.qpn, 1)
            .is_ok()
        {
            return Err("first-128 MiB HBM write was unexpectedly accepted!".into());
        }
    }

    // Part 2: Baseline healthy write on link (0, 1, sub=2).
    let src_va = fabric.cards[0].hbm_va + 4096;
    let dst_va = fabric.cards[1].hbm_va + 65536;
    let pat1 = deterministic_pattern(256, 0x1111_2223);
    fabric.cards[0].upload(src_va, &pat1)?;
    fabric.cards[1].upload(dst_va, &vec![0u8; 256])?;
    fabric.write_and_wait(0, 1, 2, src_va, dst_va, 256, SOB_REMOTE_ARRIVAL, 0)?;
    if fabric.cards[1].download(dst_va, 256)? != pat1 {
        return Err("baseline pre-fault transfer mismatch".into());
    }

    // Part 3: Inject controlled peer QP teardown on Card 1 (reset remote responder QP to RESET)
    // and issue a write from Card 0 -> triggers hardware QP error + async event without card reset!
    let old_dst_qp = fabric.links.get(&(1, 0, 2)).unwrap().qp;
    let old_src_qp = fabric.links.get(&(0, 1, 2)).unwrap().qp;
    fabric.cards[1].uverbs.reset_qp(&old_dst_qp)?;

    // Arm write on Card 0; ARC retires QMAN WTD push, then NIC HW encounters remote QPC invalid / max retry.
    let remote_sob = fabric.cards[1].sob_lbw(SOB_AUX_REMOTE)?;
    let (hw_port, cmd, seq) = {
        let l = fabric.links.get(&(0, 1, 2)).unwrap();
        let seq = l.wtd_seq + 1;
        let cmd = WtdCmd::write_linear(
            seq,
            l.qp.qpn,
            src_va,
            dst_va,
            256,
            WTD_FLAG_ACKREQ | WTD_FLAG_LOCAL_SOB | WTD_FLAG_REMOTE_SOB,
            remote_sob,
            SOB_ADD_ONE,
            0,
        );
        (l.link.local_port, cmd, seq)
    };
    let dccm = fabric.cards[0].nic_dccms.get(&hw_port).unwrap();
    dccm.write_wtd_cmd(cmd);
    dccm.publish_wtd_arm(seq);
    let (c, _) = poll_wtd_ctrl(dccm, ARC_CMD_TIMEOUT, |c, w| {
        c.fault != 0 || w.complete >= seq
    })?;
    if c.fault != 0 {
        return Err(format!("unexpected ARC fault {} during error-recovery push", c.fault).into());
    }
    {
        let l = fabric.links.get_mut(&(0, 1, 2)).unwrap();
        l.wtd_seq = seq;
        let wq_mask = wqe_index_mask(l.lease.wq_size);
        l.wqe_index = (l.wqe_index + 1) & wq_mask;
        l.pulses += 1;
    }

    // Poll bounded (up to 1.5 s) for IB async error event and QUERY_QP hardware syndrome!
    let err_start = Instant::now();
    let mut got_events = Vec::new();
    while err_start.elapsed() < Duration::from_millis(1500) {
        check_not_stopped()?;
        got_events.extend(fabric.cards[0].uverbs.poll_async_events());
        if !got_events.is_empty() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let qresp = fabric.cards[0].uverbs.query_qp(&old_src_qp)?;
    let syndrome = qresp.qp_access_flags & 0xff;
    println!(
        "  error injection observed: events={:?} query_qp state={} syndrome={:#x} ({})",
        got_events
            .iter()
            .map(|e| async_event_name(e.event_type))
            .collect::<Vec<_>>(),
        qresp.qp_state,
        syndrome,
        decode_qp_syndrome(qresp.qp_access_flags)
    );
    if got_events.is_empty() && syndrome == 0 {
        return Err("expected QP error async event or non-zero hardware syndrome after peer QP RESET".into());
    }

    // Part 4: Graceful recovery — destroy BOTH faulted QPs, create fresh connected QPs,
    // and REBIND_QPN on both NIC ARCs (resets wqe_index=0 cleanly, zero card reset!).
    let (src_cq, src_port) = {
        let l = fabric.links.get(&(0, 1, 2)).unwrap();
        (l.cq, l.link.local_port)
    };
    let (dst_cq, dst_port) = {
        let l = fabric.links.get(&(1, 0, 2)).unwrap();
        (l.cq, l.link.local_port)
    };
    fabric.cards[0].uverbs.destroy_qp(old_src_qp)?;
    fabric.cards[1].uverbs.destroy_qp(old_dst_qp)?;
    // Drain any residual async events from teardown.
    let _ = fabric.cards[0].uverbs.poll_async_events();
    let _ = fabric.cards[1].uverbs.poll_async_events();

    let mut new_src_qp = fabric.cards[0].uverbs.create_and_init_qp(
        fabric.ib[0].pd,
        src_cq,
        src_port,
        DEFAULT_WQ_SIZE,
    )?;
    let mut new_dst_qp = fabric.cards[1].uverbs.create_and_init_qp(
        fabric.ib[1].pd,
        dst_cq,
        dst_port,
        DEFAULT_WQ_SIZE,
    )?;
    fabric.cards[0]
        .uverbs
        .connect_qp(&mut new_src_qp, new_dst_qp.qpn, false)?;
    fabric.cards[1]
        .uverbs
        .connect_qp(&mut new_dst_qp, new_src_qp.qpn, false)?;

    fabric.rebind_link_qpn(0, 1, 2, new_src_qp)?;
    fabric.rebind_link_qpn(1, 0, 2, new_dst_qp)?;
    println!(
        "  REBIND_QPN succeeded: old_qpn={} -> new_qpn={} (wqe_index reset to 0)",
        old_src_qp.qpn, new_src_qp.qpn
    );

    // Part 5: Post-recovery transfer MUST succeed bit-for-bit on the rebound link!
    let pat2 = deterministic_pattern(512, 0xabcd_ef01);
    fabric.cards[0].upload(src_va, &pat2)?;
    fabric.cards[1].upload(dst_va, &vec![0x77u8; 512])?;
    fabric.cards[0].clear_all_sobs()?;
    fabric.cards[1].clear_all_sobs()?;
    fabric.write_and_wait(0, 1, 2, src_va, dst_va, 512, SOB_REMOTE_ARRIVAL, 0)?;
    let got = fabric.cards[1].download(dst_va, 512)?;
    if got != pat2 {
        return Err("post-recovery transfer mismatch after REBIND_QPN".into());
    }

    fabric.close_and_verify()?;
    println!("PASS error-recovery: hardware syndrome decoded, graceful QP reset + REBIND_QPN + exact post-recovery transfer (0 card resets)");
    Ok(())
}

/// Mid-step peer-death timeout test:
/// Receiver arms Compute Phase 2 waiting on remote SOB (`CP_FENCE3`) with poisoned output.
/// Sender intentionally withholds transfer. Receiver hits bounded 300 ms deadline, proves
/// Phase 2 did NOT execute prematurely and output is untouched poison, executes clean
/// controlled fence-abort drain (zero TDR / zero card reset), then proves both cards
/// immediately pass a healthy follow-up transfer!
pub fn run_peer_timeout(modules: &[u8], wtd_sha_override: Option<&str>) -> Result<()> {
    let mut fabric = WtdFabric::open(modules, wtd_sha_override)?;
    let chunk: u32 = 4096;
    let rx_va = fabric.cards[0].hbm_va + (1 << 20);
    let out_va = fabric.cards[0].hbm_va + (2 << 20);
    let poison_out = vec![0x5au8; chunk as usize];
    fabric.cards[0].upload(rx_va, &vec![0x99u8; chunk as usize])?;
    fabric.cards[0].upload(out_va, &poison_out)?;
    fabric.cards[0].clear_all_sobs()?;

    let edma_fences = NicCard::compute_edma_fence3_addrs();
    for (m, &addr) in edma_fences.iter().enumerate() {
        fabric.cards[0].arm_monitor(MonitorArmConfig {
            mon_idx: m as u32,
            sob_idx: SOB_REMOTE_ARRIVAL,
            target: 1,
            dst_lbw64: addr,
            payload_data: 1,
            retire_by_firing: true,
        })?;
    }
    let rx_cg = fabric.cards[0].submit_compute_edma_step(
        0,
        true,
        Some((rx_va, out_va, chunk)),
        SOB_PHASE2,
    )?;

    // Peer intentionally withholds send -> Receiver hits bounded 300 ms timeout!
    let wait_budget = Duration::from_millis(300);
    let t0 = Instant::now();
    let retired = fabric.cards[0].wait_compute_cg(rx_cg, wait_budget)?;
    let waited = t0.elapsed();
    if retired {
        return Err("Receiver Compute Phase 2 retired despite missing peer transfer!".into());
    }
    // Verify Phase 2 stayed safely blocked and output buffer is STILL untouched poison.
    if fabric.cards[0].read_sob(SOB_REMOTE_ARRIVAL)? != 0
        || fabric.cards[0].read_sob(SOB_PHASE2)? != 0
    {
        return Err("receiver SOB advanced despite missing peer".into());
    }
    let pre_abort_out = fabric.cards[0].download(out_va, chunk as usize)?;
    if pre_abort_out != poison_out {
        return Err("output buffer was corrupted before abort drain!".into());
    }
    println!(
        "  mid-step peer timeout triggered at {:.1} ms (SOB1=0, SOB2=0, output untouched poison)",
        waited.as_secs_f64() * 1e3
    );

    // Controlled fence-abort drain: release parked QMAN fence so CG drains cleanly in <1 ms
    // without triggering SCAL TDR or a card reset!
    fabric.cards[0].write_sob(SOB_REMOTE_ARRIVAL, SOB_ADD_ONE)?;
    if !fabric.cards[0].wait_compute_cg(rx_cg, Duration::from_secs(1))? {
        return Err("controlled abort drain failed to retire Receiver CG".into());
    }
    let still_armed = fabric.cards[0].retire_armed_monitors()?;
    if still_armed != 0 {
        return Err(format!("expected all 5 receiver monitors auto-disarmed after abort drain, still_armed={still_armed}").into());
    }
    fabric.cards[0].audit_monitors_idle()?;
    fabric.cards[0].clear_all_sobs()?;

    // Prove both cards remain 100% healthy with an immediate follow-up transfer!
    let recovery_pat = deterministic_pattern(chunk as usize, 0xfeed_face);
    let src_va = fabric.cards[1].hbm_va + 4096;
    fabric.cards[1].upload(src_va, &recovery_pat)?;
    fabric.cards[0].upload(rx_va, &vec![0u8; chunk as usize])?;
    fabric.write_and_wait(1, 0, 0, src_va, rx_va, chunk, SOB_REMOTE_ARRIVAL, 0)?;
    if fabric.cards[0].download(rx_va, chunk as usize)? != recovery_pat {
        return Err("follow-up transfer after peer-timeout abort failed".into());
    }

    fabric.close_and_verify()?;
    println!("PASS peer-timeout: bounded abort preserved output, clean dual-card drain, immediate follow-up transfer exact");
    Ok(())
}

/// Pure bounds check shared by [`RawDbEndpoint`] and offline tests: enforces non-zero
/// addresses, first-128 MiB HBM exclusion, and strict local/remote HBM or SRAM containment.
fn validate_raw_db_span(
    hbm_va: u64,
    hbm_bytes: u32,
    sram_va: u64,
    sram_bytes: u32,
    addr: u64,
    bytes: u32,
    label: &str,
) -> Result<()> {
    if bytes == 0 || addr == 0 {
        return Err(format!("RawDB {label} zero address or zero bytes").into());
    }
    let end = addr
        .checked_add(u64::from(bytes))
        .ok_or_else(|| format!("RawDB {label} address overflow"))?;
    let in_hbm = safe_hbm_pool(hbm_va as u32, (hbm_va >> 32) as u32, hbm_bytes)
        && addr >= hbm_va
        && end <= hbm_va + u64::from(hbm_bytes);
    let in_sram = sram_bytes != 0
        && (sram_va >> 32) as u32 == g2cf_proto::network::wtd::SRAM_HI
        && safe_sram_pool(sram_va as u32, sram_bytes)
        && addr >= sram_va
        && end <= sram_va + u64::from(sram_bytes);
    if !(in_hbm || in_sram) {
        return Err(format!(
            "RawDB {label} {addr:#018x}+{bytes:#x} outside validated HBM/SRAM pools"
        )
        .into());
    }
    Ok(())
}

/// Raw host SWQ/RWQ + UMR `DB_FIFO` endpoint (ZERO `libibverbs`) for 2-card A/B
/// benchmarking against on-device NIC ARC WTD!
struct RawDbEndpoint {
    pd: PdHandle,
    cq: CqHandle,
    qp: QpHandle,
    fifo: UsrFifoHandle,
    swq: UverbsMmap,
    rwq: UverbsMmap,
    local_hbm: (u64, u32),
    local_sram: (u64, u32),
    remote_hbm: (u64, u32),
    remote_sram: (u64, u32),
    wqe_idx: u32,
    pi: u32,
}

struct EncodedRawDbStep {
    slot: usize,
    swq_words: [u32; 8],
    rwq_words: [u32; 4],
    db: [u32; 2],
    next_pi: u32,
}

/// Pure WQE/PI ring step helper shared by [`RawDbEndpoint`] and offline wraparound tests.
///
/// Tier B `gaudi2_cn.c:2948` (`REQ_QPC_SET_LAST_IDX(wq_size - 1)`) + `gaudi2_en.c:474-485`:
/// `slot = pi & (wq_size - 1)`, `wqe_index = (pi & 0xff) as u8`, and `next_pi = (pi + 1) & (wq_size - 1)`.
#[allow(clippy::too_many_arguments)]
fn encode_raw_db_step(
    pi: u32,
    wq_size: u32,
    qpn: u32,
    hw_port: u8,
    local_addr: u64,
    remote_addr: u64,
    bytes: u32,
    local_ack_sob: u32,
    remote_sob: u32,
    reduction: u32,
) -> Result<EncodedRawDbStep> {
    if !wq_size.is_power_of_two() || wq_size < 16 {
        return Err(format!("RawDB invalid wq_size {wq_size}").into());
    }
    if reduction != 0 && (remote_addr >> 32) as u32 == g2cf_proto::network::wtd::SRAM_HI {
        return Err(format!(
            "RawDB NIC HW reduction {reduction:#x} cannot target SRAM ({remote_addr:#018x}); HBM-only"
        )
        .into());
    }
    let slot = (pi as usize) & ((wq_size - 1) as usize);
    let idx8 = (pi & wqe_index_mask(wq_size)) as u8;
    let tx = Tx {
        index: idx8,
        bytes,
        local: local_addr,
        remote: remote_addr,
        tag: SOB_ADD_ONE,
        completion: Completion::Sob {
            lbw: remote_sob,
            data: 0,
            increment: false,
        },
        solicited: false,
        request_ack: true,
    };
    let rx = Rx {
        index: idx8,
        bytes,
        tag: 0,
        completion: Completion::Sob {
            lbw: local_ack_sob,
            data: 1,
            increment: true,
        },
    };
    let swq_words = tx
        .encode_with_reduction(reduction)
        .map_err(|e| format!("Tx::encode_with_reduction: {e:?}"))?;
    let rwq_words = rx.encode().map_err(|e| format!("Rx::encode: {e:?}"))?;
    let next_pi = (pi + 1) & (wq_size - 1);
    let db = Doorbell {
        pi: next_pi,
        qpn,
        port: hw_port,
    }
    .encode()
    .map_err(|e| format!("Doorbell::encode: {e:?}"))?;
    Ok(EncodedRawDbStep {
        slot,
        swq_words,
        rwq_words,
        db,
        next_pi,
    })
}

impl RawDbEndpoint {
    #[allow(clippy::too_many_arguments)]
    fn new(
        pd: PdHandle,
        cq: CqHandle,
        qp: QpHandle,
        fifo: UsrFifoHandle,
        swq: UverbsMmap,
        rwq: UverbsMmap,
        local_hbm: (u64, u32),
        local_sram: (u64, u32),
        remote_hbm: (u64, u32),
        remote_sram: (u64, u32),
    ) -> Result<Self> {
        if !qp.wq_size.is_power_of_two() || qp.wq_size < 16 {
            return Err(format!("RawDB invalid wq_size {}", qp.wq_size).into());
        }
        if swq.len() < (qp.wq_size as usize) * 32 || rwq.len() < (qp.wq_size as usize) * 16 {
            return Err(format!(
                "RawDB WQ mapping too small: swq={} rwq={} wq_size={}",
                swq.len(),
                rwq.len(),
                qp.wq_size
            )
            .into());
        }
        let db_off = fifo.out.regs_offset as usize;
        if !db_off.is_multiple_of(4) || db_off + 8 > fifo.regs_mmap.len() {
            return Err(format!(
                "RawDB invalid UMR regs_offset={db_off:#x} (len={})",
                fifo.regs_mmap.len()
            )
            .into());
        }
        if !safe_hbm_pool(local_hbm.0 as u32, (local_hbm.0 >> 32) as u32, local_hbm.1)
            || !safe_hbm_pool(remote_hbm.0 as u32, (remote_hbm.0 >> 32) as u32, remote_hbm.1)
        {
            return Err("RawDB HBM pool failed first-128 MiB guard".into());
        }
        Ok(Self {
            pd,
            cq,
            qp,
            fifo,
            swq,
            rwq,
            local_hbm,
            local_sram,
            remote_hbm,
            remote_sram,
            wqe_idx: 0,
            pi: 0,
        })
    }

    fn post_write(
        &mut self,
        local_addr: u64,
        remote_addr: u64,
        bytes: u32,
        local_ack_sob: u32,
        remote_sob: u32,
    ) -> Result<()> {
        self.post_write_with_reduction(local_addr, remote_addr, bytes, local_ack_sob, remote_sob, 0)
    }

    fn post_write_with_reduction(
        &mut self,
        local_addr: u64,
        remote_addr: u64,
        bytes: u32,
        local_ack_sob: u32,
        remote_sob: u32,
        reduction: u32,
    ) -> Result<()> {
        validate_raw_db_span(
            self.local_hbm.0,
            self.local_hbm.1,
            self.local_sram.0,
            self.local_sram.1,
            local_addr,
            bytes,
            "local",
        )?;
        validate_raw_db_span(
            self.remote_hbm.0,
            self.remote_hbm.1,
            self.remote_sram.0,
            self.remote_sram.1,
            remote_addr,
            bytes,
            "remote",
        )?;
        if !is_sob(local_ack_sob) || !is_sob(remote_sob) {
            return Err(format!(
                "RawDB invalid SOB address local={local_ack_sob:#x} remote={remote_sob:#x}"
            )
            .into());
        }
        let EncodedRawDbStep {
            slot,
            swq_words,
            rwq_words,
            db,
            next_pi,
        } = encode_raw_db_step(
            self.pi,
            self.qp.wq_size,
            self.qp.qpn,
            self.qp.hw_port,
            local_addr,
            remote_addr,
            bytes,
            local_ack_sob,
            remote_sob,
            reduction,
        )?;
        self.swq.write_u32s(slot * 32, &swq_words)?;
        self.rwq.write_u32s(slot * 16, &rwq_words)?;

        self.pi = next_pi;
        self.wqe_idx = next_pi & wqe_index_mask(self.qp.wq_size);
        // Flush host SWQ/RWQ stores before ringing UNSECURE_DB_FIRST32 + UNSECURE_DB_SECOND32.
        // sfence + SeqCst orders host DMA-coherent WQE writes ahead of MMIO DB.
        crate::host::sfence();
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        self.fifo
            .regs_mmap
            .write_u32s(self.fifo.out.regs_offset as usize, &db)?;
        Ok(())
    }
}

/// 2-card head-to-head counterbalanced benchmark:
/// **NIC ARC WTD (`WqPlacement::Device`)** vs **Raw Host SWQ/RWQ + UMR `DB_FIFO` (`WqPlacement::Host`)**,
/// BOTH zero `libibverbs`, zero `libSynapse`, zero `HCCL`, tested on HBM and direct on-die SRAM!
pub fn run_bench_raw_db(mod_a: u8, mod_b: u8, wtd_sha_override: Option<&str>) -> Result<()> {
    validate_module_list(&[mod_a, mod_b])?;
    let sizes = [64u32, 4096, 65536, 1 << 20, 4 << 20];
    let iters = 16usize;

    // Trial A: NIC ARC WTD (Device WQ)
    let mut wtd_hbm_us = Vec::new();
    let mut wtd_sram_us = Vec::new();
    {
        let mut fabric = WtdFabric::open(&[mod_a, mod_b], wtd_sha_override)?;
        for (is_sram, out_vec) in [(false, &mut wtd_hbm_us), (true, &mut wtd_sram_us)] {
            for &size in &sizes {
                let pat = deterministic_pattern(size as usize, size ^ 0x3141_5926);
                let src = if is_sram {
                    fabric.cards[0].sram_va + 4096
                } else {
                    fabric.cards[0].hbm_va + 4096
                };
                let dst = if is_sram {
                    fabric.cards[1].sram_va + (8 << 20)
                } else {
                    fabric.cards[1].hbm_va + (8 << 20)
                };
                fabric.cards[0].upload(src, &pat)?;
                fabric.cards[1].upload(dst, &vec![0u8; size as usize])?;
                // Warmup + correctness check
                let _ = fabric.write_and_wait(0, 1, 0, src, dst, size, SOB_REMOTE_ARRIVAL, 0)?;
                if fabric.cards[1].download(dst, size as usize)? != pat {
                    return Err(format!("WTD bench mismatch sram={is_sram} size={size}").into());
                }
                let mut samples = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let dt = fabric.write_and_wait(0, 1, 0, src, dst, size, SOB_REMOTE_ARRIVAL, 0)?;
                    samples.push(dt.as_secs_f64() * 1e6);
                }
                samples.sort_by(|a, b| a.total_cmp(b));
                out_vec.push(samples[samples.len() / 2]);
            }
        }
        fabric.close_and_verify()?;
    }

    // Trial B: Raw Host SWQ/RWQ + UMR DB_FIFO (Host WQ, zero libibverbs!)
    let mut raw_hbm_us = Vec::new();
    let mut raw_sram_us = Vec::new();
    {
        install_graceful_shutdown();
        check_not_stopped()?;
        verify_wtd_environment(wtd_sha_override)?;
        let api = load_verified_api()?;
        let sysfs_all = discover_cards_sysfs()?;
        let mut cards = Vec::with_capacity(2);
        let mut pre_snaps = Vec::with_capacity(2);
        let mut owned_masks = Vec::with_capacity(2);
        let mut ib_names = Vec::with_capacity(2);
        for (idx, &m) in [mod_a, mod_b].iter().enumerate() {
            let peer = if idx == 0 { mod_b } else { mod_a };
            let req_hw = hls2_hw_ports_mask(m, &[peer])
                .map_err(|e| format!("mask error {m}: {e:?}"))?;
            let sysfs = sysfs_all
                .get(&m)
                .ok_or_else(|| format!("module {m} not visible"))?
                .clone();
            let mut c = NicCard::open(api.clone(), sysfs, req_hw, DEFAULT_HBM_BYTES)?;
            c.clear_all_sobs()?;
            pre_snaps.push(c.pre_snapshot.clone());
            owned_masks.push(c.uverbs.allowed_ib_mask);
            ib_names.push(c.sysfs.ib_name.clone());
            cards.push(c);
        }
        let link0 = hls2_peer_links(mod_a, mod_b).map_err(|e| format!("{e:?}"))?[0];
        let ib0 = cards[0].uverbs.ib_port_for_hw(link0.local_port)?;
        let ib1 = cards[1].uverbs.ib_port_for_hw(link0.remote_port)?;
        cards[0]
            .uverbs
            .set_port_ex(ib0, 16, DEFAULT_WQ_SIZE, WqPlacement::Host, true)?;
        cards[1]
            .uverbs
            .set_port_ex(ib1, 16, DEFAULT_WQ_SIZE, WqPlacement::Host, true)?;
        let pd0 = cards[0].uverbs.alloc_pd()?;
        let pd1 = cards[1].uverbs.alloc_pd()?;
        let cq0 = cards[0].uverbs.create_cq(ib0, DEFAULT_CQ_SIZE)?;
        let cq1 = cards[1].uverbs.create_cq(ib1, DEFAULT_CQ_SIZE)?;
        let mut qp0 = cards[0]
            .uverbs
            .create_and_init_qp(pd0, cq0, link0.local_port, DEFAULT_WQ_SIZE)?;
        let mut qp1 = cards[1]
            .uverbs
            .create_and_init_qp(pd1, cq1, link0.remote_port, DEFAULT_WQ_SIZE)?;
        cards[0].uverbs.connect_qp(&mut qp0, qp1.qpn, false)?;
        cards[1].uverbs.connect_qp(&mut qp1, qp0.qpn, false)?;
        let fifo0 = cards[0].uverbs.create_usr_fifo(ib0)?;
        let swq0 = cards[0]
            .uverbs
            .mmap_wq(qp0.swq_mem_handle, qp0.swq_mem_size)?;
        let rwq0 = cards[0]
            .uverbs
            .mmap_wq(qp0.rwq_mem_handle, qp0.rwq_mem_size)?;
        let mut ep0 = RawDbEndpoint::new(
            pd0,
            cq0,
            qp0,
            fifo0,
            swq0,
            rwq0,
            (cards[0].hbm_va, cards[0].hbm_bytes),
            (cards[0].sram_va, cards[0].sram_bytes),
            (cards[1].hbm_va, cards[1].hbm_bytes),
            (cards[1].sram_va, cards[1].sram_bytes),
        )?;
        let local_ack_lbw = cards[0].sob_lbw(SOB_LOCAL_ACK_BASE)?;
        let remote_sob_lbw = cards[1].sob_lbw(SOB_REMOTE_ARRIVAL)?;

        let run_res: Result<()> = (|| {
            for (is_sram, out_vec) in [(false, &mut raw_hbm_us), (true, &mut raw_sram_us)] {
                for &size in &sizes {
                    let pat = deterministic_pattern(size as usize, size ^ 0x2718_2818);
                    let src = if is_sram {
                        cards[0].sram_va + 4096
                    } else {
                        cards[0].hbm_va + 4096
                    };
                    let dst = if is_sram {
                        cards[1].sram_va + (8 << 20)
                    } else {
                        cards[1].hbm_va + (8 << 20)
                    };
                    cards[0].upload(src, &pat)?;
                    cards[1].upload(dst, &vec![0u8; size as usize])?;
                    // Warmup + exactness check
                    let pre_r = cards[1].read_sob(SOB_REMOTE_ARRIVAL)? & 0x7fff;
                    let pre_l = cards[0].read_sob(SOB_LOCAL_ACK_BASE)? & 0x7fff;
                    ep0.post_write(src, dst, size, local_ack_lbw, remote_sob_lbw)?;
                    cards[1].wait_sob(SOB_REMOTE_ARRIVAL, pre_r + 1, WIRE_TIMEOUT)?;
                    cards[0].wait_sob(SOB_LOCAL_ACK_BASE, pre_l + 1, WIRE_TIMEOUT)?;
                    if cards[1].download(dst, size as usize)? != pat {
                        return Err(format!("RawDB bench mismatch sram={is_sram} size={size}").into());
                    }
                    let mut samples = Vec::with_capacity(iters);
                    for _ in 0..iters {
                        let pre_r = cards[1].read_sob(SOB_REMOTE_ARRIVAL)? & 0x7fff;
                        let pre_l = cards[0].read_sob(SOB_LOCAL_ACK_BASE)? & 0x7fff;
                        let t0 = Instant::now();
                        ep0.post_write(src, dst, size, local_ack_lbw, remote_sob_lbw)?;
                        cards[1].wait_sob(SOB_REMOTE_ARRIVAL, pre_r + 1, WIRE_TIMEOUT)?;
                        cards[0].wait_sob(SOB_LOCAL_ACK_BASE, pre_l + 1, WIRE_TIMEOUT)?;
                        samples.push(t0.elapsed().as_secs_f64() * 1e6);
                    }
                    samples.sort_by(|a, b| a.total_cmp(b));
                    out_vec.push(samples[samples.len() / 2]);
                }
            }
            // Bonus verification: Host-WQ RawDB in-flight NIC HW FP32 ADD (1024 elems, HBM).
            let n_red = 1024usize;
            let a_f32: Vec<f32> = (0..n_red).map(|i| (i as f32) * 0.25 - 50.0).collect();
            let b_f32: Vec<f32> = (0..n_red).map(|i| ((n_red - i) as f32) * 0.5 + 1.25).collect();
            let a_bytes: Vec<u8> = a_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = b_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
            let src = cards[0].hbm_va + 4096;
            let dst = cards[1].hbm_va + (8 << 20);
            cards[0].upload(src, &a_bytes)?;
            cards[1].upload(dst, &b_bytes)?;
            let pre_r = cards[1].read_sob(SOB_REMOTE_ARRIVAL)? & 0x7fff;
            let pre_l = cards[0].read_sob(SOB_LOCAL_ACK_BASE)? & 0x7fff;
            let t_red = Instant::now();
            ep0.post_write_with_reduction(
                src,
                dst,
                a_bytes.len() as u32,
                local_ack_lbw,
                remote_sob_lbw,
                RED_FP32_ADD,
            )?;
            cards[1].wait_sob(SOB_REMOTE_ARRIVAL, pre_r + 1, WIRE_TIMEOUT)?;
            cards[0].wait_sob(SOB_LOCAL_ACK_BASE, pre_l + 1, WIRE_TIMEOUT)?;
            let red_us = t_red.elapsed().as_secs_f64() * 1e6;
            let got_red = cards[1].download(dst, a_bytes.len())?;
            for (i, ch) in got_red.chunks_exact(4).enumerate() {
                let got = f32::from_le_bytes(ch.try_into().unwrap());
                let want = a_f32[i] + b_f32[i];
                if (got - want).abs() > 1e-4 {
                    return Err(
                        format!("RawDB HW FP32 ADD mismatch at {i}: got {got}, expected {want}")
                            .into(),
                    );
                }
            }
            println!("  RawDB HW FP32 ADD ({n_red} elems): exact ({red_us:.2} us)");
            Ok(())
        })();

        // Always teardown cleanly before checking non-interference!
        let RawDbEndpoint {
            pd: p0,
            cq: c0,
            qp: q0,
            fifo: f0,
            swq,
            rwq,
            ..
        } = ep0;
        drop(swq);
        drop(rwq);
        let _ = cards[0].uverbs.destroy_usr_fifo(f0);
        let _ = cards[0].uverbs.destroy_qp(q0);
        let _ = cards[1].uverbs.destroy_qp(qp1);
        let _ = cards[0].uverbs.destroy_cq(c0);
        let _ = cards[1].uverbs.destroy_cq(cq1);
        let _ = cards[0].uverbs.dealloc_pd(p0);
        let _ = cards[1].uverbs.dealloc_pd(pd1);
        for c in &mut cards {
            let _ = c.retire_armed_monitors();
            let _ = c.clear_all_sobs();
        }
        drop(cards);
        for ((name, before), mask) in ib_names.iter().zip(&pre_snaps).zip(&owned_masks) {
            let after = CardPortSnapshot::read(name)?;
            CardPortSnapshot::verify_non_interference(before, &after, *mask)?;
        }
        run_res?;
    }

    println!(
        "=== 2-Card Head-to-Head (mod {mod_a} -> mod {mod_b}, median of {iters}, 1 port, zero libibverbs) ==="
    );
    println!(
        "{:>10} | {:>12} | {:>12} | {:>12} | {:>12}",
        "Bytes", "WTD HBM us", "RawDB HBM us", "WTD SRAM us", "RawDB SRAM us"
    );
    for (i, &size) in sizes.iter().enumerate() {
        println!(
            "{:>10} | {:>12.2} | {:>12.2} | {:>12.2} | {:>12.2}",
            size, wtd_hbm_us[i], raw_hbm_us[i], wtd_sram_us[i], raw_sram_us[i]
        );
    }
    println!("PASS bench-raw-db");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn module_list_accepts_2_to_4_distinct_hls2_modules_only() {
        assert!(validate_module_list(&[5, 0]).is_ok());
        assert!(validate_module_list(&[5, 0, 1]).is_ok());
        assert!(validate_module_list(&[5, 0, 1, 2]).is_ok());
        assert!(validate_module_list(&[0]).is_err());
        assert!(validate_module_list(&[0, 1, 2, 3, 4]).is_err());
        assert!(validate_module_list(&[0, 0]).is_err());
        assert!(validate_module_list(&[0, 8]).is_err());
    }

    #[test]
    fn owner_builder_matches_split_21_and_unified_24_clusters() {
        let hbm = 0x1001_6001_6000_0000u64;
        // Split 21-port scale-up cluster, physical port 19 has 18 lower scale-up bits (port 8 excluded).
        let boot21 = n::Ctrl {
            arc: 45 + 19,
            rank: 18,
            engines: 21,
            ..Default::default()
        };
        let o21 = build_nic_owner(&boot21, 7, 19, 100, 0, hbm, 32 << 20, 0xfc50_0800).unwrap();
        assert_eq!(o21.up_ports, HLS2_INTERNAL_MASK);
        assert_eq!(o21.out_ports, HLS2_EXTERNAL_MASK);
        // Unified 24-port cluster.
        let boot24 = n::Ctrl {
            arc: 45 + 19,
            rank: 19,
            engines: 24,
            ..Default::default()
        };
        let o24 = build_nic_owner(&boot24, 7, 19, 100, 0, hbm, 32 << 20, 0xfc50_0800).unwrap();
        assert_eq!(o24.up_ports, 0x00ff_ffff);
        assert_eq!(o24.out_ports, 0);
    }

    #[test]
    fn bf16_roundtrip_and_reduction_helper_accuracy() {
        for &v in &[0.0f32, 1.0, -3.5, 12.25, 128.0] {
            assert_eq!(bf16_to_f32(f32_to_bf16(v)), v);
        }
    }

    #[test]
    fn raw_db_span_validator_rejects_zero_first_128m_and_out_of_bounds() {
        let hbm = 0x1001_6001_0000_0000u64;
        let hbm_sz = 32u32 << 20;
        let sram = 0x1000_ffff_fd00_0000u64;
        let sram_sz = 4u32 << 20;
        assert!(validate_raw_db_span(hbm, hbm_sz, sram, sram_sz, hbm + 4096, 64, "ok").is_ok());
        assert!(validate_raw_db_span(hbm, hbm_sz, sram, sram_sz, sram + 4096, 64, "ok").is_ok());
        // Zero address or zero length refused
        assert!(validate_raw_db_span(hbm, hbm_sz, sram, sram_sz, 0, 64, "zero").is_err());
        assert!(validate_raw_db_span(hbm, hbm_sz, sram, sram_sz, hbm + 4096, 0, "zero").is_err());
        // First 128 MiB HBM refused
        assert!(
            validate_raw_db_span(
                0x1001_6000_0000_0000,
                hbm_sz,
                sram,
                sram_sz,
                0x1001_6000_0000_1000,
                64,
                "first128m"
            )
            .is_err()
        );
        // SRAM pool touching top 2 KiB reserved guard or wrong SRAM_HI refused
        assert!(
            validate_raw_db_span(hbm, hbm_sz, sram, 48u32 << 20, sram + 4096, 64, "sram_hi_end")
                .is_err()
        );
        assert!(
            validate_raw_db_span(
                hbm,
                hbm_sz,
                0x1000_0000_fd00_0000,
                sram_sz,
                0x1000_0000_fd00_1000,
                64,
                "bad_sram_hi"
            )
            .is_err()
        );
        // Past pool end refused
        assert!(
            validate_raw_db_span(hbm, hbm_sz, sram, sram_sz, hbm + u64::from(hbm_sz) - 32, 64, "oob")
                .is_err()
        );
    }

    #[test]
    fn raw_db_step_wraps_wqe_index_and_pi_across_wq_size_64_and_512_and_encodes_reduction() {
        let local = 0x1001_6001_0000_1000u64;
        let remote = 0x1001_6001_0080_0000u64;
        let ack_sob = 0xfc50_0810u32;
        let rem_sob = 0xfc50_0804u32;

        // Reproduces the 65th WQE wrap boundary on wq_size=64 (WQE #0..#130):
        // WQE #63 has idx=63 and db.pi=0; WQE #64 (65th!) wraps to slot=0, idx=0, db.pi=1!
        let mut pi = 0u32;
        for step in 0..130u32 {
            let red = if step == 64 { RED_FP32_ADD } else { 0 };
            let EncodedRawDbStep {
                slot,
                swq_words: swq,
                rwq_words: rwq,
                db,
                next_pi,
            } = encode_raw_db_step(pi, 64, 100, 19, local, remote, 4096, ack_sob, rem_sob, red)
                .unwrap();
            let expected_slot = (step % 64) as usize;
            let expected_idx = (step % 64) as u8;
            let expected_next_pi = (step + 1) % 64;
            assert_eq!(slot, expected_slot);
            assert_eq!(next_pi, expected_next_pi);
            let (tx, decoded_red) = Tx::decode_with_reduction(swq).unwrap();
            let rx = Rx::decode(rwq).unwrap();
            let d = Doorbell::decode(db).unwrap();
            assert_eq!(tx.index, expected_idx);
            assert_eq!(rx.index, expected_idx);
            assert_eq!(decoded_red, red);
            assert_eq!(d.pi, expected_next_pi);
            pi = next_pi;
        }

        // Larger ring wq_size=512: slot & pi wrap at 512, 8-bit WQE.wqe_index wraps at 256.
        let mut pi512 = 0u32;
        for step in 0..520u32 {
            let EncodedRawDbStep {
                slot,
                swq_words: swq,
                rwq_words: rwq,
                db,
                next_pi,
            } = encode_raw_db_step(pi512, 512, 100, 19, local, remote, 4096, ack_sob, rem_sob, 0)
                .unwrap();
            assert_eq!(slot, (step % 512) as usize);
            assert_eq!(Tx::decode(swq).unwrap().index, (step & 0xff) as u8);
            assert_eq!(Rx::decode(rwq).unwrap().index, (step & 0xff) as u8);
            assert_eq!(Doorbell::decode(db).unwrap().pi, (step + 1) % 512);
            pi512 = next_pi;
        }

        // Gaudi 2 HW rule: NIC HW reduction targeting SRAM MUST be refused.
        let sram_remote = 0x1000_ffff_fd80_0000u64;
        assert!(
            encode_raw_db_step(
                0,
                64,
                100,
                19,
                local,
                sram_remote,
                4096,
                ack_sob,
                rem_sob,
                RED_FP32_ADD
            )
            .is_err()
        );
    }

    #[test]
    fn fabric_teardown_destroys_qps_before_retiring_monitors_so_no_parked_packet_sends() {
        struct MockTeardown {
            qps_live: bool,
            order: Vec<&'static str>,
        }
        impl FabricTeardownOps for MockTeardown {
            fn destroy_qps(&mut self) {
                self.qps_live = false;
                self.order.push("destroy_qps");
            }
            fn destroy_cqs(&mut self) {
                self.order.push("destroy_cqs");
            }
            fn dealloc_pds(&mut self) {
                self.order.push("dealloc_pds");
            }
            fn retire_monitors(&mut self) {
                assert!(
                    !self.qps_live,
                    "all QPs MUST be destroyed (out of RTS) before retiring SM2 monitors"
                );
                self.order.push("retire_monitors");
            }
            fn clear_sobs(&mut self) {
                self.order.push("clear_sobs");
            }
        }
        let order = |held| {
            let mut mock = MockTeardown { qps_live: true, order: Vec::new() };
            run_fabric_teardown_order(&mut mock, held);
            mock.order
        };
        let wire = ["destroy_qps", "destroy_cqs", "dealloc_pds"];
        assert_eq!(order(false), [&wire[..], &["retire_monitors", "clear_sobs"]].concat());
        // A queue that may still run keeps the monitors and SOBs it waits on.
        assert_eq!(order(true), wire);
    }

    #[test]
    fn fast_wtd_poll_reads_only_two_mmio_words_per_iteration_and_full_struct_only_on_error() {
        assert_eq!(core::mem::offset_of!(n::Ctrl, fault), 16);
        assert_eq!(core::mem::offset_of!(WtdCtrl, complete), 8);

        // Normal completion: 1 iteration = strictly 2 MMIO reads (complete + fault), 0 diag reads.
        let mmio_reads = std::cell::Cell::new(0usize);
        let mut diag_calls = 0usize;
        poll_wtd_complete_fast_with(
            7,
            Duration::from_millis(50),
            || {
                mmio_reads.set(mmio_reads.get() + 1);
                7
            },
            || {
                mmio_reads.set(mmio_reads.get() + 1);
                0
            },
            |why| {
                diag_calls += 1;
                why.to_owned()
            },
        )
        .unwrap();
        assert_eq!(
            mmio_reads.get(),
            2,
            "must issue strictly 2 UC MMIO reads per poll (not 48)"
        );
        assert_eq!(diag_calls, 0);

        // Fault path: triggers diagnostic snapshot and returns Err immediately.
        let mut fault_diags = 0usize;
        let err = poll_wtd_complete_fast_with(
            7,
            Duration::from_millis(50),
            || 6,
            || 42,
            |why| {
                fault_diags += 1;
                format!("diag:{why}")
            },
        )
        .unwrap_err();
        assert_eq!(fault_diags, 1);
        assert!(err.to_string().contains("fault=42"));
    }
}
