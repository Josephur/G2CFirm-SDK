// SPDX-License-Identifier: MIT OR Apache-2.0
//! Shared connection, lease, wiring proof and error drain for both consumers.
use super::*;
use crate::runtime::{
    collective::{uverbs, qprobe, nic_card::{self, LocalNicCard, Dccms, NetworkSync}, sm2::Sm2PoolLayout},
    dag::DagSession,
};
use crate::arena::{Arena, Span};

/// The original eDMA qualification uses its small standalone card. All SDK
/// work uses the session supplied by the caller, including the TPC CLI.
enum Compute {
    Probe(Box<LocalNicCard>),
    Resident {
        // These two mappings must drop before the session's device.
        ports: Box<(Dccms, NetworkSync)>,
        dag: Box<DagSession>,
    },
}

pub(super) struct LiveCard {
    // Drop the verbs context first on every early return.
    uverbs: uverbs::UverbsContext,
    compute: Compute,
    module_id: u8,
    pre_snapshot: CardPortSnapshot,
    hbm: Span,
    shared: Span,
    sram: (u32,u32),
}

impl LiveCard {
    fn probe(card: NicCard) -> Result<Self> {
        if card.shared_core_addr() != card.shared_device_va() as u32 {
            return Err("exchange probe core address mismatch".into());
        }
        Ok(Self {
            module_id: card.module_id,
            pre_snapshot: card.pre_snapshot.clone(),
            hbm: Arena::hbm(card.hbm_va, u64::from(card.hbm_bytes))?.backing(),
            shared: Arena::hbm(card.shared_device_va(),card.shared_bytes())?.backing(),
            sram: (0,0),
            uverbs: card.uverbs,
            compute: Compute::Probe(Box::new(card.local)),
        })
    }

    fn attach(dag: DagSession, mask: u32) -> Result<Self> {
        let (sysfs, hbm, shared) = dag.exchange_info()?;
        let pre_snapshot = NicCard::check_links(sysfs, mask)?;
        let dev = dag.exchange_device();
        let uverbs = NicCard::attach_links(sysfs, mask, dev.fd)?;
        let ports = nic_card::map_network(&dev.api, dev.scal, dev.fd, sysfs, mask,
            Sm2PoolLayout::UnifiedNet, |name, lookup| dev.find(name,lookup))?;
        let memory = session::ExchangeMemory::offline(hbm)?;
        Ok(Self {
            module_id: sysfs.module_id, pre_snapshot, hbm, shared,
            sram: (memory.sram.address() as u32, u32::try_from(memory.sram.bytes())?),
            uverbs,
            compute: Compute::Resident { ports: Box::new(ports), dag: Box::new(dag) },
        })
    }

    pub(super) fn dag(&self) -> Result<&DagSession> {
        match &self.compute {
            Compute::Resident {dag,..} => Ok(dag),
            Compute::Probe(_) => Err("probe has no resident DAG session".into()),
        }
    }

    pub(super) fn dag_mut(&mut self) -> Result<&mut DagSession> {
        match &mut self.compute {
            Compute::Resident {dag,..} => Ok(dag),
            Compute::Probe(_) => Err("probe has no resident DAG session".into()),
        }
    }

    fn dccms(&self) -> &Dccms {
        match &self.compute {
            Compute::Probe(c) => &c.nic_dccms,
            Compute::Resident {ports,..} => &ports.0,
        }
    }

    fn sm2(&self) -> &NetworkSync {
        match &self.compute {
            Compute::Probe(c) => &c.sm2,
            Compute::Resident {ports,..} => &ports.1,
        }
    }

    fn sm2_mut(&mut self) -> &mut NetworkSync {
        match &mut self.compute {
            Compute::Probe(c) => &mut c.sm2,
            Compute::Resident {ports,..} => &mut ports.1,
        }
    }

    // Internal PDMA can address wiring and commands. Public data transfers
    // have a separate resident-buffer check and cannot use either range.
    fn internal(&self, addr: u64, len: usize) -> Result<Span> {
        for region in [self.hbm,self.shared] {
            if let Some(off) = addr.checked_sub(region.address())
                && let Ok(span) = region.subspan(off,len as u64) {
                return Ok(span);
            }
        }
        Err("transfer outside exchange storage".into())
    }

    fn close(self, retain: bool) -> Result<()> {
        drop(self.uverbs);
        match self.compute {
            Compute::Resident { ports, mut dag } => {
                drop(ports);
                if retain { dag.retain_exchange_device(); }
                dag.close()
            }
            Compute::Probe(mut card) => {
                if retain { card.hold(); }
                Ok(())
            }
        }
    }
}

struct LiveCardIb {
    pd: PdHandle,
    cqs: BTreeMap<u8, CqHandle>,
}

pub(super) struct LiveSingleRankFabric {
    card: Option<LiveCard>,
    ib: Option<LiveCardIb>,
    qps: BTreeMap<(usize, u8), QpHandle>,
    owned_ib_mask: u64,
    pre_snapshot: CardPortSnapshot,
    ib_name: String,
    qps_destroyed: bool,
    qp_errors: Vec<String>,
}

impl LiveSingleRankFabric {
    pub(super) fn attach(
        plan: &ProgExchangePlan,
        rank: usize,
        dag: DagSession,
    ) -> Result<(Self, [[u32; 3]; HLS2_MODULES])> {
        let card = LiveCard::attach(dag, plan.hw_port_masks[rank])?;
        let owned_ib_mask = card.uverbs.allowed_ib_mask;
        let pre_snapshot = card.pre_snapshot.clone();
        let ib_name = card.pre_snapshot.ib_name.clone();
        let req_links = plan.required_qp_links();
        let mut qps: BTreeMap<(usize, u8), QpHandle> = BTreeMap::new();
        let mut cqs: BTreeMap<u8, CqHandle> = BTreeMap::new();
        let mut qpns = [[0u32; 3]; HLS2_MODULES];
        let pd = card.uverbs.alloc_pd()?;
        let mut errs = Vec::new();
        for &(src, dst, sub, link) in &req_links {
            if src != rank {
                continue;
            }
            let ib_port = match card.uverbs.ib_port_for_hw(link.local_port) {
                Ok(p) => p,
                Err(e) => {
                    errs.push(format!("mod {} hw {}: {e}", plan.modules[rank], link.local_port));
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
                errs.push(format!(
                    "mod {} ib_port={ib_port} hw {}: {e}",
                    plan.modules[rank], link.local_port
                ));
                continue;
            }
            let cq = match card.uverbs.create_cq(ib_port, DEFAULT_CQ_SIZE) {
                Ok(c) => c,
                Err(e) => {
                    errs.push(format!("mod {} CREATE_CQ hw {}: {e}", plan.modules[rank], link.local_port));
                    continue;
                }
            };
            cqs.insert(link.local_port, cq);
            match card
                .uverbs
                .create_and_init_qp(pd, cq, link.local_port, DEFAULT_WQ_SIZE)
            {
                Ok(qp) => {
                    qpns[dst][usize::from(sub)] = qp.qpn;
                    qps.insert((dst, sub), qp);
                }
                Err(e) => errs.push(format!(
                    "mod {} CREATE_QP hw {}: {e}",
                    plan.modules[rank], link.local_port
                )),
            }
        }
        if !errs.is_empty() {
            for (_, qp) in qps {
                let _ = card.uverbs.destroy_qp(qp);
            }
            for (_, cq) in cqs {
                let _ = card.uverbs.destroy_cq(cq);
            }
            let _ = card.uverbs.dealloc_pd(pd);
            return Err(format!("IB attach failed (0 packets sent): {}", errs.join(" | ")).into());
        }
        Ok((
            Self {
                card: Some(card),
                ib: Some(LiveCardIb { pd, cqs }),
                qps,
                owned_ib_mask,
                pre_snapshot,
                ib_name,
                qps_destroyed: false,
                qp_errors: Vec::new(),
            },
            qpns,
        ))
    }

    pub(super) fn connect_peers(
        &mut self,
        plan: &ProgExchangePlan,
        rank: usize,
        peers: &[session::RankConnectInfo],
    ) -> Result<()> {
        let card = self.card.as_ref().ok_or("detached participant card")?;
        let mut errs = Vec::new();
        for (&(dst, sub), qp) in &mut self.qps {
            let remote_qpn = match peers
                .get(dst)
                .ok_or_else(|| -> Box<dyn std::error::Error> { format!("missing peer rank {dst}").into() })
                .and_then(|p| p.qpn_for(rank, sub))
            {
                Ok(q) => q,
                Err(e) => {
                    errs.push(e.to_string());
                    continue;
                }
            };
            if let Err(e) = card.uverbs.connect_qp(qp, remote_qpn, false) {
                errs.push(format!(
                    "CONNECT_QP mod {} hw {} -> mod {}: {e}",
                    plan.modules[rank], qp.hw_port, plan.modules[dst]
                ));
                continue;
            }
            match card.uverbs.query_qp(qp) {
                Ok(info) if info.qp_state == 3 && info.dest_qp_num == remote_qpn => {}
                Ok(info) => errs.push(format!(
                    "QUERY_QP mod {} hw {}: state={} dest_qpn={} (expected 3, {remote_qpn})",
                    plan.modules[rank], qp.hw_port, info.qp_state, info.dest_qp_num
                )),
                Err(e) => errs.push(format!(
                    "QUERY_QP mod {} hw {}: {e}",
                    plan.modules[rank], qp.hw_port
                )),
            }
        }
        if !errs.is_empty() {
            return Err(format!("IB connect failed (0 packets sent): {}", errs.join(" | ")).into());
        }
        Ok(())
    }

    pub(super) fn card_ref(&self) -> Result<&LiveCard> {
        self.card.as_ref().ok_or_else(|| "participant closed".into())
    }

    pub(super) fn card_mut(&mut self) -> Result<&mut LiveCard> {
        self.card.as_mut().ok_or_else(|| "participant closed".into())
    }

    pub(super) fn dag(&self) -> Result<&DagSession> {
        self.card_ref()?.dag()
    }

    pub(super) fn dag_mut(&mut self) -> Result<&mut DagSession> {
        self.card_mut()?.dag_mut()
    }

    pub(super) fn hbm_va(&self) -> u64 {
        self.card.as_ref().map_or(0, |c| c.hbm.address())
    }

    pub(super) fn hbm_bytes(&self) -> u32 {
        self.card.as_ref().map_or(0, |c| c.hbm.bytes() as u32)
    }

    pub(super) fn shared_device_va(&self) -> u64 {
        self.card.as_ref().map_or(0, |c| c.shared.address())
    }

    pub(super) fn shared_core_addr(&self) -> u32 {
        self.card.as_ref().map_or(0, |c| c.shared.address() as u32)
    }

    pub(super) fn shared_bytes(&self) -> u64 {
        self.card.as_ref().map_or(0, |c| c.shared.bytes())
    }

    pub(super) fn sram_pool(&self) -> (u32, u32) {
        self.card.as_ref().map_or((0, 0), |c| c.sram)
    }

    pub(super) fn local_qpn(&self, dst: usize, sub: u8) -> Result<u32> {
        self.qps
            .get(&(dst, sub))
            .map(|q| q.qpn)
            .ok_or_else(|| format!("missing local QP for peer rank {dst} sub={sub}").into())
    }

    pub(super) fn dccm(&self, hw_port: u8) -> Result<&nic_card::NicDccmMap> {
        self.card_ref()?
            .dccms()
            .get(&hw_port)
            .ok_or_else(|| "missing NIC DCCM".into())
    }

    pub(super) fn sm2(&self) -> Result<&NetworkSync> {
        Ok(self.card_ref()?.sm2())
    }

    pub(super) fn sm2_mut(&mut self) -> Result<&mut NetworkSync> {
        Ok(self.card_mut()?.sm2_mut())
    }

    pub(super) fn upload(&mut self, dst_va: u64, data: &[u8]) -> Result<()> {
        let c = self.card_mut()?;
        let span = c.internal(dst_va, data.len())?;
        c.dag_mut()?.exchange_upload(span, data)
    }

    pub(super) fn check_async_errors(&self) -> Result<()> {
        let card = self.card_ref()?;
        let events: Vec<AsyncEvent> = card.uverbs.poll_async_events();
        for ev in events {
            let name = async_event_name(ev.event_type);
            if matches!(ev.event_type, 0 | 1 | 2 | 3 | 7 | 8 | 10) {
                let mut detail = format!(
                    "mod {} IB async event {name} (type={}, element={:#x})",
                    card.module_id, ev.event_type, ev.element
                );
                for qp in self.qps.values() {
                    if let Ok(info) = card.uverbs.query_qp(qp)
                        && (info.qp_access_flags & 0xff) != 0
                    {
                        let _ = write!(
                            detail,
                            " [hw {} qpn {} state={} syndrome={:#x}({})]",
                            qp.hw_port,
                            qp.qpn,
                            info.qp_state,
                            info.qp_access_flags & 0xff,
                            decode_qp_syndrome(info.qp_access_flags)
                        );
                    }
                }
                return Err(detail.into());
            }
        }
        Ok(())
    }

    pub(super) fn destroy_all_qps(&mut self) {
        if self.qps_destroyed {
            return;
        }
        self.qps_destroyed = true;
        let qps = std::mem::take(&mut self.qps);
        if let Some(card) = self.card.as_ref() {
            for (_, qp) in qps {
                if let Err(e) = card.uverbs.destroy_qp(qp) {
                    self.qp_errors.push(e.to_string());
                }
            }
        }
    }

    pub(super) fn qps_closed_cleanly(&self) -> bool {
        self.qps_destroyed && self.qp_errors.is_empty()
    }

    fn close_links(&mut self) {
        self.destroy_all_qps();
        if let (Some(card), Some(st)) = (self.card.as_ref(), self.ib.take()) {
            for &cq in st.cqs.values() {
                if let Err(e) = card.uverbs.destroy_cq(cq) {
                    self.qp_errors.push(e.to_string());
                }
            }
            if let Err(e) = card.uverbs.dealloc_pd(st.pd) {
                self.qp_errors.push(e.to_string());
            }
        }
    }

    fn verify_non_interference(&self) -> Result<()> {
        if self.ib_name.is_empty() {
            return Ok(());
        }
        let after = CardPortSnapshot::read(&self.ib_name)?;
        CardPortSnapshot::verify_non_interference(
            &self.pre_snapshot,
            &after,
            self.owned_ib_mask,
        )
    }

    pub(super) fn disconnect(mut self, health: &CardHealthSnapshot, retain: bool) -> Result<()> {
        self.destroy_all_qps();
        let audit = self.verify_non_interference();
        self.close_links();
        let mut errors = std::mem::take(&mut self.qp_errors);
        if let Some(card) = self.card.take()
            && let Err(e) = card.close(retain)
        {
            errors.push(e.to_string());
        }
        drop(self);
        if retain {
            println!("{}", format_runner_reset_check(std::slice::from_ref(health)));
            if let Err(e) = audit {
                errors.push(e.to_string());
            }
            return Err(format!(
                "NOT_DRAINED: device mappings retained until process exit. {}",
                errors.join(", ")
            )
            .into());
        }
        check_closed(std::slice::from_ref(health))?;
        audit?;
        if !errors.is_empty() {
            return Err(errors.join(", ").into());
        }
        Ok(())
    }
}

impl Drop for LiveSingleRankFabric {
    fn drop(&mut self) {
        self.close_links();
    }
}

pub(super) struct LiveProgExchangeFabric {
    pub(super) cards: Vec<LiveCard>,
    ib: Vec<LiveCardIb>,
    qps: BTreeMap<(usize, usize, u8), QpHandle>,
    owned_ib_masks: Vec<u64>,
    pre_snapshots: Vec<CardPortSnapshot>,
    ib_names: Vec<String>,
    qps_destroyed: bool,
    qp_errors: Vec<String>,
}

impl LiveProgExchangeFabric {
    pub(super) fn clock_tick(&self, card:usize) -> Result<u64> {
        match &self.cards[card].compute {
            Compute::Probe(p) => p.clock_tick(),
            Compute::Resident {..} => Err("standalone timing requires a probe session".into()),
        }
    }

    fn open(
        plan: &ProgExchangePlan,
        api: std::sync::Arc<crate::scal::Api>,
        selected_sysfs: Vec<uverbs::CardSysfs>,
    ) -> Result<Self> {
        let cards = selected_sysfs.into_iter().enumerate().map(|(i,sysfs)| {
            LiveCard::probe(NicCard::open_for_prog_exchange(api.clone(), sysfs,
                plan.hw_port_masks[i], plan.hbm_layout.total_hbm_bytes)?)
        }).collect::<Result<Vec<_>>>()?;
        Self::connect_cards(plan,cards)
    }

    pub(super) fn join(plan: &ProgExchangePlan, sessions: Vec<DagSession>) -> Result<Self> {
        let cards = sessions.into_iter().enumerate().map(|(c,dag)|
            LiveCard::attach(dag,plan.hw_port_masks[c])).collect::<Result<Vec<_>>>()?;
        Self::connect_cards(plan,cards)
    }

    fn connect_cards(plan: &ProgExchangePlan, cards: Vec<LiveCard>) -> Result<Self> {
        let n_cards = plan.modules.len();
        let owned_ib_masks = cards.iter().map(|card| card.uverbs.allowed_ib_mask).collect();
        let pre_snapshots = cards.iter().map(|card| card.pre_snapshot.clone()).collect();
        let ib_names = cards.iter().map(|card| card.pre_snapshot.ib_name.clone()).collect();

        // Phase 1: ALLOC_PD, SET_PORT_EX (Device WQ, advanced=1), CREATE_CQ, CREATE_QP -> INIT.
        let req_links = plan.required_qp_links();
        let mut ib: Vec<Option<LiveCardIb>> = (0..n_cards).map(|_| None).collect();
        let mut qps: BTreeMap<(usize, usize, u8), QpHandle> = BTreeMap::new();
        let mut errs = Vec::new();

        for i in 0..n_cards {
            let pd = match cards[i].uverbs.alloc_pd() {
                Ok(pd) => pd,
                Err(e) => {
                    errs.push(format!("mod {} ALLOC_PD: {e}", plan.modules[i]));
                    continue;
                }
            };
            let mut cqs = BTreeMap::new();
            for &(src, dst, sub, link) in &req_links {
                if src != i {
                    continue;
                }
                let ib_port = match cards[i].uverbs.ib_port_for_hw(link.local_port) {
                    Ok(p) => p,
                    Err(e) => {
                        errs.push(format!("mod {} hw {}: {e}", plan.modules[i], link.local_port));
                        continue;
                    }
                };
                if let Err(e) = cards[i].uverbs.set_port_ex(
                    ib_port,
                    16,
                    DEFAULT_WQ_SIZE,
                    WqPlacement::Device,
                    true,
                ) {
                    errs.push(format!(
                        "mod {} ib_port={ib_port} hw {}: {e}",
                        plan.modules[i], link.local_port
                    ));
                    continue;
                }
                let cq = match cards[i].uverbs.create_cq(ib_port, DEFAULT_CQ_SIZE) {
                    Ok(c) => c,
                    Err(e) => {
                        errs.push(format!("mod {} CREATE_CQ hw {}: {e}", plan.modules[i], link.local_port));
                        continue;
                    }
                };
                cqs.insert(link.local_port, cq);
                match cards[i]
                    .uverbs
                    .create_and_init_qp(pd, cq, link.local_port, DEFAULT_WQ_SIZE)
                {
                    Ok(qp) => {
                        qps.insert((src, dst, sub), qp);
                    }
                    Err(e) => errs.push(format!(
                        "mod {} CREATE_QP hw {}: {e}",
                        plan.modules[i], link.local_port
                    )),
                }
            }
            ib[i] = Some(LiveCardIb { pd, cqs });
        }

        // Phase 2: INIT -> RTR -> RTS with QUERY_QP verification (still 0 wire packets).
        let peer_qpns: BTreeMap<(usize, usize, u8), u32> =
            qps.iter().map(|(&k, qp)| (k, qp.qpn)).collect();
        for (&(src, dst, sub), qp) in &mut qps {
            if let Some(&remote_qpn) = peer_qpns.get(&(dst, src, sub)) {
                if let Err(e) = cards[src].uverbs.connect_qp(qp, remote_qpn, false) {
                    errs.push(format!(
                        "CONNECT_QP mod {} hw {} -> mod {}: {e}",
                        plan.modules[src], qp.hw_port, plan.modules[dst]
                    ));
                    continue;
                }
                match cards[src].uverbs.query_qp(qp) {
                    Ok(info) if info.qp_state == 3 && info.dest_qp_num == remote_qpn => {}
                    Ok(info) => errs.push(format!(
                        "QUERY_QP mod {} hw {}: state={} dest_qpn={} (expected 3, {remote_qpn})",
                        plan.modules[src], qp.hw_port, info.qp_state, info.dest_qp_num
                    )),
                    Err(e) => errs.push(format!(
                        "QUERY_QP mod {} hw {}: {e}",
                        plan.modules[src], qp.hw_port
                    )),
                }
            }
        }

        if !errs.is_empty() {
            for ((src, _, _), qp) in qps {
                if let Some(c) = cards.get(src) {
                    let _ = c.uverbs.destroy_qp(qp);
                }
            }
            for (i, st) in ib.into_iter().enumerate() {
                if let (Some(c), Some(st)) = (cards.get(i), st) {
                    for (_, cq) in st.cqs {
                        let _ = c.uverbs.destroy_cq(cq);
                    }
                    let _ = c.uverbs.dealloc_pd(st.pd);
                }
            }
            return Err(format!("IB setup failed (0 packets sent): {}", errs.join(" | ")).into());
        }

        Ok(Self {
            cards,
            ib: ib.into_iter().map(Option::unwrap).collect(),
            qps,
            owned_ib_masks,
            pre_snapshots,
            ib_names,
            qps_destroyed: false,
            qp_errors: vec![],
        })
    }
}

impl LiveProgExchangeFabric {
    fn close_links(&mut self) {
        self.destroy_all_qps();
        for (i, st) in self.ib.drain(..).enumerate() {
            for &cq in st.cqs.values() {
                if let Err(e) = self.cards[i].uverbs.destroy_cq(cq) {
                    self.qp_errors.push(e.to_string());
                }
            }
            if let Err(e) = self.cards[i].uverbs.dealloc_pd(st.pd) {
                self.qp_errors.push(e.to_string());
            }
        }
    }
}

impl Drop for LiveProgExchangeFabric {
    fn drop(&mut self) {
        self.close_links();
    }
}

impl ProgExchangeFabric for LiveProgExchangeFabric {
    fn card_count(&self) -> usize {
        self.cards.len()
    }
    fn hbm_va(&self, card: usize) -> u64 {
        self.cards[card].hbm.address()
    }
    fn hbm_bytes(&self, card: usize) -> u32 {
        self.cards[card].hbm.bytes() as u32
    }
    fn shared_device_va(&self, card: usize) -> u64 {
        self.cards[card].shared.address()
    }
    fn shared_core_addr(&self, card: usize) -> u32 {
        self.cards[card].shared.address() as u32
    }
    fn shared_bytes(&self, card: usize) -> u64 {
        self.cards[card].shared.bytes()
    }
    fn qpn(&self, src: usize, dst: usize, sub: u8) -> Result<u32> {
        self.qps
            .get(&(src, dst, sub))
            .map(|q| q.qpn)
            .ok_or_else(|| format!("missing QP for ({src}->{dst}, sub={sub})").into())
    }
    fn read_ctrl(&self, card: usize, hw_port: u8) -> Result<n::Ctrl> {
        Ok(self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .read_ctrl())
    }
    fn read_ctrl_status(&self, card: usize, hw_port: u8) -> Result<(u32, u32)> {
        Ok(self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .read_ctrl_status())
    }
    fn read_prog_ctrl(&self, card: usize, hw_port: u8) -> Result<ProgCtrl> {
        Ok(self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .read_prog_ctrl())
    }
    fn read_prog_idle_snapshot(&self, card: usize, hw_port: u8) -> Result<(u32, u32, u32, u64)> {
        Ok(self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .read_prog_idle_snapshot())
    }
    fn read_prog_run_status(&self, card: usize, hw_port: u8) -> Result<(u32, u32)> {
        Ok(self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .read_prog_run_status())
    }
    fn read_prog_armed_status(&self, card: usize, hw_port: u8) -> Result<(u32, u32, u32, u32)> {
        Ok(self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .read_prog_armed_status())
    }
    fn read_prog_done_status(&self, card: usize, hw_port: u8) -> Result<(u32, u32)> {
        Ok(self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .read_prog_done_status())
    }
    fn read_prog_completion_counts(&self, card: usize, hw_port: u8) -> Result<(u32, u64)> {
        Ok(self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .read_prog_completion_counts())
    }
    fn read_prog_dir_entry(&self, card: usize, hw_port: u8, prog_id: u32) -> Result<ProgDirEntry> {
        Ok(self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .read_prog_dir_entry(prog_id))
    }
    fn read_prog_dir_header(&self, card: usize, hw_port: u8, prog_id: u32) -> Result<(u32, u32)> {
        Ok(self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .read_prog_dir_header(prog_id))
    }
    fn read_prog_markers(&self, card: usize, hw_port: u8) -> Result<[u32; 8]> {
        Ok(self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .read_prog_markers())
    }
    fn write_owner(&mut self, card: usize, hw_port: u8, owner: n::Owner) -> Result<()> {
        self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .write_owner(owner);
        Ok(())
    }
    fn write_wtd_lease(&mut self, card: usize, hw_port: u8, lease: WtdLease) -> Result<()> {
        self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .write_wtd_lease(lease);
        Ok(())
    }
    fn write_mode(&mut self, card: usize, hw_port: u8, mode: u32) -> Result<()> {
        self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .write_mode(mode);
        Ok(())
    }
    fn publish_bind(&mut self, card: usize, hw_port: u8, cookie: u32) -> Result<()> {
        self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .publish_bind(cookie);
        Ok(())
    }
    fn write_wtd_cmd(&mut self, card: usize, hw_port: u8, cmd: WtdCmd) -> Result<()> {
        self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .write_wtd_cmd(cmd);
        Ok(())
    }
    fn publish_wtd_arm(&mut self, card: usize, hw_port: u8, seq: u32) -> Result<()> {
        self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .publish_wtd_arm(seq);
        Ok(())
    }
    fn read_wtd_complete(&self, card: usize, hw_port: u8) -> Result<u32> {
        Ok(self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .read_wtd_complete())
    }
    fn write_prog_cmd(&mut self, card: usize, hw_port: u8, cmd: ProgCmd) -> Result<()> {
        self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .write_prog_cmd(cmd);
        Ok(())
    }
    fn publish_prog_arm(&mut self, card: usize, hw_port: u8, seq: u32) -> Result<()> {
        self.cards[card]
            .dccms()
            .get(&hw_port)
            .ok_or("missing NIC DCCM")?
            .publish_prog_arm(seq);
        Ok(())
    }
    fn read_sob(&self, card: usize, idx: u32) -> Result<u32> {
        self.cards[card].sm2().read_sob(idx)
    }
    fn write_sob(&mut self, card: usize, idx: u32, raw_val: u32) -> Result<()> {
        self.cards[card].sm2_mut().write_sob(idx, raw_val)
    }
    fn clear_sob(&mut self, card: usize, idx: u32) -> Result<()> {
        self.cards[card].sm2_mut().clear_sob(idx)
    }
    fn clear_all_sobs(&mut self, card: usize) -> Result<()> {
        self.cards[card].sm2_mut().clear_all_sobs()
    }
    fn read_mon_status(&self, card: usize, mon_idx: u32) -> Result<u32> {
        self.cards[card].sm2().read_mon_status(mon_idx)
    }
    fn configure_monitor_unarmed(&mut self, card: usize, cfg: MonitorArmConfig) -> Result<u32> {
        self.cards[card].sm2_mut().configure_monitor_unarmed(cfg)
    }
    fn retire_nic_monitors_only(&mut self, card: usize) -> Result<usize> {
        self.cards[card].sm2_mut().retire_nic_monitors_only()
    }
    fn retire_armed_monitors(&mut self, card: usize) -> Result<usize> {
        self.cards[card].sm2_mut().retire_armed_monitors()
    }
    fn audit_pool_monitors_idle(&self, card: usize) -> Result<Vec<u32>> {
        self.cards[card].sm2().audit_pool_monitors_idle()
    }
    fn upload(&mut self, card: usize, dst_va: u64, data: &[u8]) -> Result<()> {
        let c = &mut self.cards[card];
        let span = c.internal(dst_va, data.len())?;
        match &mut c.compute {
            Compute::Probe(p) => p.upload(dst_va,data),
            Compute::Resident {dag,..} => dag.exchange_upload(span,data),
        }
    }
    fn download(&mut self, card: usize, src_va: u64, bytes: usize) -> Result<Vec<u8>> {
        let c = &mut self.cards[card];
        let span = c.internal(src_va, bytes)?;
        match &mut c.compute {
            Compute::Probe(p) => p.download(src_va,bytes),
            Compute::Resident {dag,..} => dag.exchange_download(span),
        }
    }
    fn upload_compute_edma_programs(
        &mut self,
        card: usize,
        shared_offset: u64,
        programs: &[Vec<u32>; 5],
    ) -> Result<Job> {
        match &mut self.cards[card].compute {
            Compute::Probe(p) => p.upload_compute_edma_programs(shared_offset, programs),
            Compute::Resident {..} => Err("raw eDMA probe unavailable on a DAG session".into()),
        }
    }
    fn dispatch_compute_edma_chain(&mut self, card: usize, jobs: &[Job]) -> Result<u64> {
        match &mut self.cards[card].compute {
            Compute::Probe(p) => p.dispatch_compute_edma_chain(jobs),
            Compute::Resident {..} => Err("raw eDMA probe unavailable on a DAG session".into()),
        }
    }
    fn wait_compute_cg(&mut self, card: usize, target: u64, timeout: Duration) -> Result<bool> {
        match &mut self.cards[card].compute {
            Compute::Probe(p) => p.wait_compute_cg(target, timeout),
            Compute::Resident {dag,..} => dag.poll_exchange(target,timeout,false),
        }
    }
    fn drain_compute_cg(&mut self, card: usize, target: u64, timeout: Duration) -> Result<bool> {
        match &mut self.cards[card].compute {
            Compute::Probe(p) => p.drain_compute_cg(target, timeout),
            Compute::Resident {dag,..} => dag.poll_exchange(target,timeout,true),
        }
    }
    fn destroy_all_qps(&mut self) {
        if self.qps_destroyed {
            return;
        }
        self.qps_destroyed = true;
        let qps = std::mem::take(&mut self.qps);
        for ((src, _, _), qp) in qps {
            if let Some(c) = self.cards.get(src) {
                if let Err(e) = c.uverbs.destroy_qp(qp) {
                    self.qp_errors.push(e.to_string());
                }
            }
        }
    }
    fn qps_closed_cleanly(&self) -> bool {
        self.qps_destroyed && self.qp_errors.is_empty()
    }
    fn sram_pool(&self, card: usize) -> (u32, u32) {
        self.cards[card].sram
    }
    fn check_async_errors(&self, card: usize) -> Result<()> {
        let events: Vec<AsyncEvent> = self.cards[card].uverbs.poll_async_events();
        for ev in events {
            let name = async_event_name(ev.event_type);
            if matches!(ev.event_type, 0 | 1 | 2 | 3 | 7 | 8 | 10) {
                let mut detail = format!(
                    "mod {} IB async event {name} (type={}, element={:#x})",
                    self.cards[card].module_id, ev.event_type, ev.element
                );
                for (&(src, _, _), qp) in &self.qps {
                    if src == card
                        && let Ok(info) = self.cards[card].uverbs.query_qp(qp)
                        && (info.qp_access_flags & 0xff) != 0
                    {
                        let _ = write!(
                            detail,
                            " [hw {} qpn {} state={} syndrome={:#x}({})]",
                            qp.hw_port,
                            qp.qpn,
                            info.qp_state,
                            info.qp_access_flags & 0xff,
                            decode_qp_syndrome(info.qp_access_flags)
                        );
                    }
                }
                return Err(detail.into());
            }
        }
        Ok(())
    }
    fn verify_non_interference(&self) -> Result<()> {
        for i in 0..self.cards.len() {
            if self.ib_names[i].is_empty() {
                continue;
            }
            let after = CardPortSnapshot::read(&self.ib_names[i])?;
            CardPortSnapshot::verify_non_interference(
                &self.pre_snapshots[i],
                &after,
                self.owned_ib_masks[i],
            )?;
        }
        Ok(())
    }
    fn check_stop(&self) -> Result<()> {
        check_not_stopped()
    }
}

fn poll_port_prog_until_idle(
    fab: &mut impl ProgExchangeFabric,
    card: usize,
    hw_port: u8,
    seq: u32,
    deadline: Instant,
    label: &str,
) -> Result<()> {
    loop {
        fab.check_stop()?;
        fab.poll_progress()?;
        fab.check_async_errors(card)?;
        let (state, fault) = fab.read_ctrl_status(card, hw_port)?;
        if state == n::FAULT || fault != 0 {
            let pc = fab.read_prog_ctrl(card, hw_port)?;
            return Err(format!(
                "{label}: card {card} hw {hw_port} NIC ARC faulted state={state} fault={fault} prog_state={} completed={} wait_polls={}",
                pc.state, pc.completed_exchanges, pc.wait_polls
            )
            .into());
        }
        let (complete, prog_state) = fab.read_prog_done_status(card, hw_port)?;
        if complete == seq && prog_state == PROG_STATE_IDLE {
            return Ok(());
        }
        if Instant::now() >= deadline {
            let pc = fab.read_prog_ctrl(card, hw_port)?;
            return Err(format!(
                "{label}: timeout waiting card {card} hw {hw_port} prog seq={seq} (issued={} complete={} state={} completed={})",
                pc.issued, pc.complete, pc.state, pc.completed_exchanges
            )
            .into());
        }
        std::hint::spin_loop();
    }
}

pub(super) fn wait_port_prog_idle(
    fab: &mut impl ProgExchangeFabric,
    card: usize,
    hw_port: u8,
    seq: u32,
    deadline: Instant,
    label: &str,
) -> Result<ProgCtrl> {
    poll_port_prog_until_idle(fab, card, hw_port, seq, deadline, label)?;
    fab.read_prog_ctrl(card, hw_port)
}

/// Wait until `complete == seq && state == PROG_STATE_IDLE` using targeted 2-word
/// BAR0 reads (`read_ctrl_status` + `read_prog_done_status`), then read only the
/// 3 completion counter words `(completed_exchanges, pulses)` (7 words total on a
/// 1-poll hit vs 48 words for full `read_ctrl` + `read_prog_ctrl`).
pub(super) fn wait_port_prog_done(
    fab: &mut impl ProgExchangeFabric,
    card: usize,
    hw_port: u8,
    seq: u32,
    deadline: Instant,
    label: &str,
) -> Result<(u32, u64)> {
    poll_port_prog_until_idle(fab, card, hw_port, seq, deadline, label)?;
    fab.read_prog_completion_counts(card, hw_port)
}

pub(super) fn port_is_halted(pc: &g2cf_proto::network::prog::ProgCtrl) -> bool {
    pc.arm == pc.issued
        && ((pc.state == PROG_STATE_IDLE && pc.complete == pc.arm)
            || pc.state == g2cf_proto::network::prog::PROG_STATE_ABORTING)
}

fn all_ports_halted(plan: &ProgExchangePlan, fab: &impl ProgExchangeFabric) -> bool {
    plan.active_ports.iter().all(|p| {
        fab.read_prog_ctrl(p.src_card, p.link.local_port)
            .is_ok_and(|pc| port_is_halted(&pc))
    })
}

/// uncoordinated fault/error teardown across ALL cards (NO ring reuse):
/// 1. Issue `PROG_ABORT` on all live `RUNNING` NIC ARCs across all cards (halts refills).
///    and let the slots already in the rings run out ([`TEARDOWN_QUIET`]).
/// 2. **`destroy_all_qps()` FIRST** across all cards (`QPS_RESET`, zero parked wire sends!).
/// 3. Disarm all NIC monitors silently (`retire_armed_monitors` on all cards).
/// 4. Drain any active `compute_edma` CGs across all cards via bounded `sob_set(max_drain_arr_write)`
///    on `arr[0..=1]` (guaranteed `>= max_decrements` and `<< 32,767`).
/// 5. **NEVER clear any SOB on ANY card if ANY card failed to drain** (prevents parked `-T`
///    underflow `SM2_AXI_ERROR_RESPONSE` hard card reset!).
pub(super) fn teardown_uncoordinated_all_cards(
    plan: &ProgExchangePlan,
    fab: &mut impl ProgExchangeFabric,
    port_seqs: &mut BTreeMap<(usize, u8), u32>,
    active_cgs: &[Option<u64>],
) -> DrainState {
    // A stop can race the ARC reading LAUNCH. An IDLE snapshot alone is
    // insufficient, and overwriting that mailbox before issued == arm
    // violates the firmware's command stability check. Poll every port,
    // publishing ABORT once per accepted launch, even if it started late.
    let end = Instant::now() + Duration::from_millis(50);
    let halted = loop {
        let mut pending = false;
        for p in &plan.active_ports {
            let key = (p.src_card, p.link.local_port);
            let Ok(pc) = fab.read_prog_ctrl(key.0, key.1) else {
                pending = true;
                continue;
            };
            if pc.arm != pc.issued {
                pending = true;
                continue;
            }
            if port_is_halted(&pc) {
                continue;
            }
            pending = true;
            if pc.state == PROG_STATE_RUNNING
                && port_seqs.get(&key) == Some(&pc.issued)
                && fab.read_ctrl(key.0, key.1).is_ok_and(|c| c.state == n::READY && c.fault == 0)
            {
                let seq = next_seq(pc.issued);
                port_seqs.insert(key, seq);
                if fab.write_prog_cmd(key.0, key.1, ProgCmd::abort(seq)).is_ok() {
                    let _ = fab.publish_prog_arm(key.0, key.1, seq);
                }
            }
        }
        if !pending {
            break true;
        }
        if Instant::now() >= end {
            // One last read-only look decides `halted` without writing or waiting
            // again: ports that acknowledged ABORT on the pass that crossed `end`
            // are already halted.
            break all_ports_halted(plan, fab);
        }
        let _ = fab.poll_progress();
        std::hint::spin_loop();
    };

    // After a stop request every card is still running. With refills halted, the up to 8
    // slots left per port run out and the chain stalls by itself. Give that a moment, so
    // no slot pushes a work request to a QP that was just destroyed.
    let t_quiet = Instant::now();
    while t_quiet.elapsed() < TEARDOWN_QUIET {
        let _ = fab.poll_progress();
        std::hint::spin_loop();
    }

    // 2. destroy ALL QPs FIRST across all cards so QPC VALID=0 and zero
    //    parked wire sends can ever leave any port!
    fab.destroy_all_qps();

    // 3. Silently disarm ONLY NIC-targeting monitors (0..24) so draining compute_edma
    //    cannot trigger any parked NIC ring slots against destroyed QPs, while leaving
    //    each card's DCORE0_EDMA_0 waiter monitor (row 793) armed on arr[0] or arr[1]!
    let mut safe = halted && fab.qps_closed_cleanly();
    for c in 0..fab.card_count() {
        safe &= fab.retire_nic_monitors_only(c).is_ok();
    }
    // Without a verified disarm, draining compute could ring a destroyed QP.
    if !safe { return DrainState::NotDrained; }

    // 4. Drain eDMA or mixed-DAG compute CGs on all cards with a bounded release.
    let mut all_compute_drained = true;
    let release = sob_set(plan.sob_bounds.max_drain_arr_write as u16)
        .expect("plan validated max_drain_arr_write fits 15-bit SOB");
    for (c, &cg_opt) in active_cgs.iter().enumerate() {
        if let Some(cg_target) = cg_opt {
            if cg_target == CG_TARGET_UNKNOWN {
                all_compute_drained = false;
                continue;
            }
            all_compute_drained &= fab.write_sob(c, SOB_ARR0_IDX, release).is_ok();
            all_compute_drained &= fab.write_sob(c, SOB_ARR1_IDX, release).is_ok();
            let _ = fab.poll_progress();
            let ok = matches!(fab.drain_compute_cg(c, cg_target, Duration::from_secs(2)), Ok(true));
            if !ok {
                all_compute_drained = false;
            }
        }
    }
    // Retire any remaining network-pool waiter monitors after compute drained.
    for c in 0..fab.card_count() {
        all_compute_drained &= fab.retire_armed_monitors(c).is_ok();
    }

    // 5. NEVER clear any SOB on ANY card if ANY card failed to drain!
    if all_compute_drained {
        for c in 0..fab.card_count() {
            if fab.clear_all_sobs(c).is_err() { return DrainState::NotDrained; }
        }
        DrainState::Drained
    } else {
        DrainState::NotDrained
    }
}

pub(super) type Bindings = BTreeMap<(usize, u8), (n::Owner, WtdLease, u32)>;

// Check the entire group before touching any counters, table or command
// bytes. A rejected layout has no armed work and needs no disposal writes.
pub(super) fn check_arenas(plan: &ProgExchangePlan, fab: &impl ProgExchangeFabric, standalone: bool) -> Result<()> {
    if fab.card_count()!=plan.modules.len() { return Err("exchange card count mismatch".into()); }
    for (c,module) in plan.modules.iter().enumerate() {
        let va = fab.hbm_va(c);
        let len = fab.hbm_bytes(c);
        let required = plan.hbm_layout.total_hbm_bytes;
        if len < required || !safe_hbm_pool(va as u32,(va>>32) as u32,len) {
            return Err(format!("module {module} global_hbm {va:#x}+{len} invalid or shorter than {required} bytes").into());
        }
        let shared = fab.shared_device_va(c);
        let core = fab.shared_core_addr(c);
        let sb = fab.shared_bytes(c);
        plan.check_shared_layout(core,sb,standalone).map_err(|e| format!("module {module}: {e}"))?;
        if core!=shared as u32 || !safe_hbm_pool(core,(shared>>32) as u32,u32::try_from(sb)?)
            || (shared < va+u64::from(len) && va < shared+sb) {
            return Err(format!("module {module} invalid shared mapping or overlap with lease").into());
        }
    }
    Ok(())
}

pub(super) fn bind_and_probe(
    plan: &ProgExchangePlan,
    fab: &mut impl ProgExchangeFabric,
    hard_deadline: Instant,
    wiring_links_verified: &mut usize,
    edma: bool,
) -> std::result::Result<Bindings, (bool, String)> {
    let n_cards = plan.modules.len();
    for c in 0..n_cards {
        fab.clear_all_sobs(c).map_err(|e| (false, e.to_string()))?;
        fab.audit_pool_monitors_idle(c)
            .map_err(|e| (false, format!("card {c} pre-run monitor audit failed: {e}")))?;
    }

    // ---- Stage 1: Authenticate & bind every active scale-up NIC ARC ----
    let expected_caps = n::caps(n::NIC_UP) | CAP_WTD | CAP_WTD_PROG;
    let mut bound_meta = Bindings::new();
    for (p_idx, p) in plan.active_ports.iter().enumerate() {
        let hw = p.link.local_port;
        let hw_u32 = u32::from(hw);
        let ctrl0 = fab
            .read_ctrl(p.src_card, hw)
            .map_err(|e| (false, e.to_string()))?;
        if ctrl0.magic != n::MAGIC
            || ctrl0.abi != n::ABI
            || ctrl0.caps != expected_caps
            || ctrl0.state != n::UNBOUND
            || ctrl0.fault != 0
            || ctrl0.arc != 45 + hw_u32
        {
            return Err((
                false,
                format!(
                    "card {} hw {hw}: NIC ARC header mismatch magic={:#x} abi={} caps={:#x} state={} fault={} arc={}",
                    p.src_card, ctrl0.magic, ctrl0.abi, ctrl0.caps, ctrl0.state, ctrl0.fault, ctrl0.arc
                ),
            ));
        }
        // Confirm heartbeat advances.
        let hb0 = ctrl0.heartbeat;
        let hb_t0 = Instant::now();
        while fab.read_ctrl(p.src_card, hw).map_err(|e| (false, e.to_string()))?.heartbeat == hb0 {
            fab.check_stop().map_err(|e| (false, e.to_string()))?;
            if hb_t0.elapsed() > Duration::from_millis(500) {
                return Err((
                    false,
                    format!("card {} hw {hw}: NIC ARC heartbeat stalled at {hb0}", p.src_card),
                ));
            }
            std::hint::spin_loop();
        }

        let qpn = fab
            .qpn(p.src_card, p.dst_card, p.sub_nic)
            .map_err(|e| (false, e.to_string()))?;
        let (up_ports, out_ports) =
            qprobe::scale_up_port_masks(&ctrl0).map_err(|e| (false, e.to_string()))?;
        let cookie = 0x1751_0001u32.wrapping_add((p_idx as u32) * 17) | 1;
        let src_va = fab.hbm_va(p.src_card);
        let src_bytes = fab.hbm_bytes(p.src_card);
        let dst_va = fab.hbm_va(p.dst_card);
        let dst_bytes = fab.hbm_bytes(p.dst_card);
        let owner = n::Owner {
            cookie,
            role: n::NIC_UP,
            arc: ctrl0.arc,
            rank: ctrl0.rank,
            engines: ctrl0.engines,
            queue_mask: 3,
            up_ports,
            out_ports,
            slot: hw_u32,
            qpn,
            comm: 0,
            peer: u32::from(plan.modules[p.dst_card]),
            pool_lo: src_va as u32,
            pool_hi: (src_va >> 32) as u32,
            pool_bytes: src_bytes,
            sob_lbw: G2CF_NET_SOB_BASE * 4
                + g2cf_proto::network::sm2::SM2_BASE_LBW
                + NET_TRIG_OFFSET * 4,
            sob_count: 40, // SM2 792..=831, disjoint from 768..=791 (local_ack_sob)
            ..n::Owner::default()
        };
        let lease = WtdLease {
            magic: WTD_MAGIC,
            abi: n::ABI,
            cookie,
            local_ack_sob: local_ack_sob_for_port(hw_u32),
            remote_pool_lo: dst_va as u32,
            remote_pool_hi: (dst_va >> 32) as u32,
            remote_pool_bytes: dst_bytes,
            remote_sob_lbw: PROG_ARR0_LBW,
            remote_sob_count: 2,
            peer_module: u32::from(plan.modules[p.dst_card]),
            peer_port: u32::from(p.link.remote_port),
            wq_size: DEFAULT_WQ_SIZE,
            timeout_polls: WTD_MAX_TIMEOUT,
            local_sram_lo: fab.sram_pool(p.src_card).0,
            local_sram_bytes: fab.sram_pool(p.src_card).1,
            remote_sram_lo: fab.sram_pool(p.dst_card).0,
            remote_sram_bytes: fab.sram_pool(p.dst_card).1,
            reserved: [0; 15],
        };
        owner
            .validate()
            .map_err(|e| (false, format!("Owner invalid card {} hw {hw}: {e:?}", p.src_card)))?;
        lease
            .validate(&owner)
            .map_err(|e| (false, format!("WtdLease invalid card {} hw {hw}: {e:?}", p.src_card)))?;

        fab.write_owner(p.src_card, hw, owner).map_err(|e| (false, e.to_string()))?;
        fab.write_wtd_lease(p.src_card, hw, lease).map_err(|e| (false, e.to_string()))?;
        fab.write_mode(p.src_card, hw, n::MAILBOX).map_err(|e| (false, e.to_string()))?;
        fab.publish_bind(p.src_card, hw, cookie).map_err(|e| (false, e.to_string()))?;

        let bind_dl = hard_deadline.min(Instant::now() + Duration::from_secs(2));
        loop {
            fab.check_stop().map_err(|e| (false, e.to_string()))?;
            fab.poll_progress().map_err(|e| (false, e.to_string()))?;
            let c = fab.read_ctrl(p.src_card, hw).map_err(|e| (false, e.to_string()))?;
            if c.state == n::FAULT || c.fault != 0 {
                return Err((
                    false,
                    format!("card {} hw {hw} bind probe faulted state={} fault={}", p.src_card, c.state, c.fault),
                ));
            }
            if c.state == n::READY {
                break;
            }
            if Instant::now() >= bind_dl {
                return Err((false, format!("card {} hw {hw} bind probe timed out", p.src_card)));
            }
            std::hint::spin_loop();
        }
        let ack = fab.read_sob(p.src_card, hw_u32).map_err(|e| (false, e.to_string()))? & SOB_MAX_VAL;
        if ack != 1 {
            return Err((
                true,
                format!("card {} hw {hw} bind WTD_PROBE local_ack_sob={ack}, expected 1", p.src_card),
            ));
        }
        fab.clear_sob(p.src_card, hw_u32).map_err(|e| (false, e.to_string()))?;

        // Configure this port's self-arming NIC monitor UNARMED via sm2.rs.
        let fence_addr = nic_qman_fence3_addr(hw)
            .map_err(|e| (false, format!("nic_qman_fence3_addr({hw}): {e:?}")))?;
        fab.configure_monitor_unarmed(
            p.src_card,
            MonitorArmConfig {
                mon_idx: hw_u32,
                sob_idx: NET_TRIG_OFFSET + p.trig_lane * 3,
                target: 1,
                dst_lbw64: fence_addr,
                payload_data: 1,
                retire_by_firing: false,
            },
        )
        .map_err(|e| (false, format!("card {} hw {hw} NIC monitor config failed: {e}", p.src_card)))?;
        bound_meta.insert((p.src_card, hw), (owner, lease, qpn));
    }

    if edma {
        // Configure each card's DCORE0_EDMA_0 waiter monitor (row 793) UNARMED.
        let edma0_fence = compute_edma_fence3_addrs()[0];
        for c in 0..n_cards {
            fab.configure_monitor_unarmed(
                c,
                MonitorArmConfig {
                    mon_idx: MON_WAITER_IDX,
                    sob_idx: SOB_ARR0_IDX,
                    target: 1,
                    dst_lbw64: edma0_fence,
                    payload_data: 1,
                    retire_by_firing: false,
                },
            )
            .map_err(|e| (false, format!("card {c} waiter monitor config failed: {e}")))?;
            // Upload immutable 64 B return-ack payload & poison ack dst.
            let ack_pat: Vec<u8> = (0..RETURN_ACK_BYTES as usize)
                .map(|i| 0x41u8.wrapping_add(i as u8).wrapping_add((c as u8) * 11))
                .collect();
            fab.upload(c, fab.hbm_va(c) + plan.hbm_layout.ack_src_off, &ack_pat)
                .map_err(|e| (false, e.to_string()))?;
            fab.upload(
                c,
                fab.hbm_va(c) + plan.hbm_layout.ack_dst_off,
                &vec![0xeeu8; RETURN_ACK_BYTES as usize],
            )
            .map_err(|e| (false, e.to_string()))?;
        }
    }

    // ---- Stage 2: Isolated per-port 64 B physical wiring proof before first chained exchange ----
    for (idx, p) in plan.active_ports.iter().enumerate() {
        let hw = p.link.local_port;
        let hw_u32 = u32::from(hw);
        let (owner, lease, qpn) = &bound_meta[&(p.src_card, hw)];
        let src_va = fab.hbm_va(p.src_card) + plan.hbm_layout.wiring_probe_off;
        let dst_va = fab.hbm_va(p.dst_card) + plan.hbm_layout.wiring_probe_off + 4096;
        let probe_pat: Vec<u8> = (0..64usize)
            .map(|b| (0x31u8).wrapping_add(idx as u8).wrapping_mul(3) ^ (b as u8))
            .collect();
        let poison_pat = vec![0xdau8; 64];
        fab.upload(p.src_card, src_va, &probe_pat).map_err(|e| (false, e.to_string()))?;
        fab.upload(p.dst_card, dst_va, &poison_pat).map_err(|e| (false, e.to_string()))?;
        fab.clear_sob(p.dst_card, SOB_ARR0_IDX).map_err(|e| (false, e.to_string()))?;
        fab.clear_sob(p.src_card, hw_u32).map_err(|e| (false, e.to_string()))?;

        let cmd = WtdCmd::write_linear(
            1,
            *qpn,
            src_va,
            dst_va,
            64,
            WTD_FLAG_ACKREQ | WTD_FLAG_LOCAL_SOB | WTD_FLAG_REMOTE_SOB,
            PROG_ARR0_LBW,
            SOB_ADD_ONE,
            0,
        );
        cmd.validate(owner, lease, *qpn, 1)
            .map_err(|e| (false, format!("wiring probe WtdCmd invalid: {e:?}")))?;
        fab.write_wtd_cmd(p.src_card, hw, cmd).map_err(|e| (false, e.to_string()))?;
        fab.publish_wtd_arm(p.src_card, hw, 1).map_err(|e| (false, e.to_string()))?;

        let dl = hard_deadline.min(Instant::now() + Duration::from_secs(2));
        loop {
            fab.check_stop().map_err(|e| (false, e.to_string()))?;
            fab.poll_progress().map_err(|e| (false, e.to_string()))?;
            fab.check_async_errors(p.src_card).map_err(|e| (false, e.to_string()))?;
            fab.check_async_errors(p.dst_card).map_err(|e| (false, e.to_string()))?;
            let ctrl = fab.read_ctrl(p.src_card, hw).map_err(|e| (false, e.to_string()))?;
            if ctrl.fault != 0 {
                return Err((
                    false,
                    format!("wiring probe ARC fault {} on card {} hw {hw}", ctrl.fault, p.src_card),
                ));
            }
            let done = fab.read_wtd_complete(p.src_card, hw).map_err(|e| (false, e.to_string()))?;
            let arr = fab.read_sob(p.dst_card, SOB_ARR0_IDX).map_err(|e| (false, e.to_string()))? & SOB_MAX_VAL;
            let lack = fab.read_sob(p.src_card, hw_u32).map_err(|e| (false, e.to_string()))? & SOB_MAX_VAL;
            if done >= 1 && arr == 1 && lack == 1 {
                break;
            }
            if arr > 1 || lack > 1 {
                return Err((
                    true,
                    format!("wiring probe unexpected SOB arr={arr} lack={lack} on card {} hw {hw}", p.src_card),
                ));
            }
            if Instant::now() >= dl {
                return Err((
                    false,
                    format!(
                        "wiring probe timeout mod {} hw {hw} -> mod {} hw {} (done={done} arr={arr} lack={lack})",
                        plan.modules[p.src_card], plan.modules[p.dst_card], p.link.remote_port
                    ),
                ));
            }
            std::hint::spin_loop();
        }
        let got = fab.download(p.dst_card, dst_va, 64).map_err(|e| (false, e.to_string()))?;
        if got != probe_pat {
            return Err((
                true,
                format!(
                    "wiring probe payload mismatch mod {} hw {hw} -> mod {} hw {}",
                    plan.modules[p.src_card], plan.modules[p.dst_card], p.link.remote_port
                ),
            ));
        }
        fab.clear_sob(p.dst_card, SOB_ARR0_IDX).map_err(|e| (false, e.to_string()))?;
        fab.clear_sob(p.src_card, hw_u32).map_err(|e| (false, e.to_string()))?;
        *wiring_links_verified += 1;
    }
    println!(
        "  WIRING_PROOF PASS: {wiring_links_verified}/{} directed scale-up links verified bit-exact (64 B)",
        plan.active_ports.len()
    );

    Ok(bound_meta)
}

pub(super) fn connect(plan: &ProgExchangePlan, override_sha: Option<&str>)
    -> Result<(LiveProgExchangeFabric, Vec<CardHealthSnapshot>)>
{
    // Refuse helper roles & unverified SCAL overrides BEFORE opening any accelerator!
    verify_prog_environment_for_cards(plan.modules.len(), override_sha)?;
    let api = load_verified_api()?;
    let sysfs_all = discover_cards_sysfs()?;
    let mut selected_sysfs = Vec::with_capacity(plan.modules.len());
    let mut pre_health = Vec::with_capacity(plan.modules.len());
    for &m in &plan.modules {
        let s = sysfs_all
            .get(&m)
            .ok_or_else(|| format!("module {m} not found in /sys/class/accel"))?
            .clone();
        pre_health.push(CardHealthSnapshot::read(s.accel_index, s.module_id)?);
        selected_sysfs.push(s);
    }
    verify_pre_open_operational(&pre_health)?;

    match LiveProgExchangeFabric::open(plan, api, selected_sysfs) {
        Ok(fab) => Ok((fab, pre_health)),
        Err(err) => {
            check_closed(&pre_health)?;
            Err(err)
        }
    }

}

pub(in crate::runtime) fn check_closed(pre_health: &[CardHealthSnapshot]) -> Result<()> {
    println!("{}", format_runner_reset_check(pre_health));
    let (checks, error) = match verify_post_close_health(pre_health) {
        Ok(checks) => (checks, None),
        Err((checks, err)) => (checks, Some(err)),
    };
    for check in checks { println!("{}", check.format_line()); }
    if let Some(err) = error {
        return Err(format!("post-close card health check FAILED: {err}").into());
    }
    Ok(())
}

/// Check the cards of a probe after its teardown. A held device stays open
/// until the process ends, so only the runner can check the card then.
pub(in crate::runtime) fn check_released(health: &[CardHealthSnapshot], held: bool) -> Result<()> {
    if held {
        println!("{}", format_runner_reset_check(health));
        return Ok(());
    }
    check_closed(health)
}

pub(super) fn disconnect(mut fab: LiveProgExchangeFabric, health: &[CardHealthSnapshot], retain: bool) -> Result<()> {
    fab.destroy_all_qps();
    let audit = fab.verify_non_interference();
    fab.close_links();
    let mut errors = std::mem::take(&mut fab.qp_errors);
    for card in fab.cards.drain(..) {
        if let Err(e) = card.close(retain) { errors.push(e.to_string()); }
    }
    drop(fab);
    if retain {
        // The owner must exit. A real post-close status check is possible
        // only in the runner, after the last device descriptor is gone.
        println!("{}", format_runner_reset_check(health));
        if let Err(e) = audit { errors.push(e.to_string()); }
        return Err(format!("NOT_DRAINED: device mappings retained until process exit. {}",errors.join(", ")).into());
    }
    check_closed(health)?;
    audit?;
    if !errors.is_empty() { return Err(errors.join(", ").into()); }
    Ok(())
}
