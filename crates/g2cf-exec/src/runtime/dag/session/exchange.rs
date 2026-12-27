// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exchange-capable stock and Compact sessions. The group borrows the normal allocator,
//! kernel bindings, stream cursor and completion state from each owned session.
use super::*;
use crate::runtime::collective::{
    ExchangeGraph, ExchangeLayout, ExchangeMemory, ExchangeScale,
    nic_card::{check_not_stopped, load_verified_api, verify_joined_images},
    prog_exchange::{check_closed, session::{COMMAND_POOL, PREFIX}},
    uverbs::{CardHealthSnapshot, CardPortSnapshot, CardSysfs, discover_cards_sysfs, verify_pre_open_operational},
};
use g2cf_proto::network::wtd::safe_hbm_pool;
use crate::runtime::collective::prog_exchange::session::ExchangeImage;

use crate::runtime::submit::ExchangeQueue;

impl ExchangeImage {
    pub(in crate::runtime) fn graph(&self) -> &Dag {
        match self {
            Self::Fixed(dag) => dag,
            Self::Resident(program) => &program.graph,
        }
    }
}

pub(super) struct ExchangeStorage {
    sysfs: CardSysfs,
    ports: CardPortSnapshot,
    health: Option<CardHealthSnapshot>,
    allocation: Span,
    tables: Span,
    scale: ExchangeScale,
    saved_monitors: Vec<(usize,u32)>,
}

impl ExchangeStorage {
    pub(super) fn check_health(&mut self) -> Result<()> {
        if let Some(snapshot) = self.health.take() {
            check_closed(&[snapshot])?;
        }
        Ok(())
    }
}

impl Drop for ExchangeStorage {
    fn drop(&mut self) {
        if let Err(e) = self.check_health() {
            eprintln!("exchange health check failed: {e}");
        }
    }
}

fn lease_size(bytes: u32) -> Result<u32> {
    if bytes == 0 || !u64::from(bytes).is_multiple_of(PAGE) {
        return Err("exchange HBM must be a positive multiple of 4096 bytes".into());
    }
    bytes.checked_add(PREFIX as u32).ok_or_else(|| "exchange lease including prefix exceeds u32".into())
}

// Pure admission runs for both dry lowering and the real SCAL opener.
// Setup pages are already deducted from the corresponding shared limit.
fn exchange_sizes(config: DagConfig, compact: bool, scale: ExchangeScale) -> Result<(u64,u64)> {
    let limit = if compact { MAX_COMPACT_SHARED_BYTES } else { MAX_STOCK_SHARED_BYTES };
    let config = config.check_capacity(limit - scale.table_bytes() - COMMAND_POOL)?;
    let (private,shared) = if compact {
        (config.total_hbm_bytes_compact()? - config.hbm_bytes,config.total_shared_bytes_compact()?)
    } else {
        (H6_BYTES,config.total_shared_bytes()?)
    };
    Ok((private,shared+COMMAND_POOL))
}

impl ResidentState {
    fn add_exchange_storage(&mut self, allocation: Span, tables: Span, shared: Span, scale: ExchangeScale) -> Result<()> {
        let memory = ExchangeMemory::offline_for_cards(allocation,if scale==ExchangeScale::Standard {4} else {8})?;
        let mut regions = self.hbm.segment_spans();
        // Arena checks the full 64-bit user aperture. NIC safety additionally
        // excludes the first 128 MiB even for ordinary compute allocations.
        let first_safe = (u64::from(g2cf_proto::mme_indirect::G2CF_HBM_VA_PREFIX_VAL) << 32)
            | u64::from(g2cf_proto::network::wtd::HBM_SAFE_MIN_LO);
        if self.h6_reserved.address() < first_safe || regions.iter().any(|s| s.address() < first_safe) {
            return Err("resident HBM overlaps the reserved prefix".into());
        }
        regions.extend([self.h6_reserved, self.sram_backing, shared, allocation, tables]);
        if self.compact.is_some() {
            regions.push(Arena::hbm(self.h6_reserved.address()+H6_BYTES,COMPACT_RESERVE_BYTES)?.backing());
        }
        let bytes = scale.table_bytes();
        if self.exchange_hbm.is_some() || !Span::disjoint(&regions)
            || !self.sram_backing.contains(memory.sram) || tables.bytes() != bytes
            || !tables.address().is_multiple_of(PAGE)
            || !Session::dag_shared_mapping(tables.address() as u32, bytes)
            || !safe_hbm_pool(tables.address() as u32, (tables.address() >> 32) as u32, bytes as u32)
        {
            return Err("invalid or overlapping exchange arenas".into());
        }
        self.data_buffers.push(memory.hbm);
        self.exchange_hbm = Some(memory.hbm);
        Ok(())
    }

    fn validate_exchange_bindings(&self, graph: &ExchangeGraph<'_>) -> Result<()> {
        self.check_healthy()?;
        if graph.buffers.iter().any(|&b| !self.data_buffers.iter().any(|s| s.contains(b)))
            || graph.kernels.iter().any(|&(span,k)| !self.staged_kernels.iter().any(|s|
                s.span == span && s.digest == k.digest() && s.needs_h6 == k.needs_h6()))
        {
            return Err("exchange requires resident data and staged kernels on this card".into());
        }
        Ok(())
    }

    #[cfg(test)]
    fn compile_exchange(&self, graph: &ExchangeGraph<'_>, commands: Span, pool: &SyncPool, layout: ExchangeLayout) -> Result<Dag> {
        self.validate_exchange_bindings(graph)?;
        let kernels: Vec<_> = self.staged_kernels.iter().map(|k| k.binding()).collect();
        let proof = self.h6_verified.as_ref().map(|p| (p,self.h6_reserved));
        let policy = layout.signaling(0);
        Ok(Dag::compile(&GraphNodes::plain(&graph.nodes).reusing(&graph.reuse),
            &graph.buffers, commands, &kernels, pool, proof, policy)?)
    }
}

impl DagSession {
    /// Open a stock or Compact compute session on one explicit module with the pinned
    /// exchange image and compute-net configuration. The normal 64-bit data
    /// capacity is independent of the additional page-aligned exchange HBM
    /// (plus a private 1 MiB prefix) and 32 MiB shared command arena.
    ///
    /// Requires the normal exclusive device lease for every selected card.
    /// `compute-net.json` selects stock compute. `mme-sram-net.json` selects
    /// the pinned Compact pair. Both share 24 MiB of command pages with
    /// the normal resident allocator. At most 96 MiB minus two setup pages
    /// (three for Compact) remain for caller-specified commands and code.
    /// Hold the participating cards exclusively in one process. Move these
    /// sessions into [crate::runtime::collective::ExchangeSession::join] on
    /// the opening thread before preparing any graph with exchange nodes.
    pub fn open_exchange(module: u8, config: DagConfig, exchange_bytes: u32) -> Result<Self> {
        Self::open_exchange_for_scale(module,config,exchange_bytes,ExchangeScale::Standard)
    }

    /// Explicitly select the group layout before making any resident allocations.
    /// For five to eight cards use [ExchangeScale::QualifyFiveToEight] on
    /// every participant. This layout is unqualified on hardware. Tables
    /// use 16 MiB and command pages use 24 MiB before caller allocations.
    pub fn open_exchange_for_scale(module: u8, config: DagConfig, exchange_bytes: u32, scale: ExchangeScale)
        -> Result<Self> {
        let size = lease_size(exchange_bytes)?;
        if module >= 8 { return Err("exchange module outside 0..8".into()); }
        let compact = verify_joined_images(1)?;
        let (private,shared) = exchange_sizes(config,compact,scale)?;
        let tables_size = scale.table_bytes();
        let images = if compact {Images::DagCompactReports} else {Images::Stock};
        crate::runtime::lease()?;
        let api = load_verified_api()?;
        let sysfs = discover_cards_sysfs()?.remove(&module).ok_or("exchange module absent")?;
        let ports = CardPortSnapshot::read(&sysfs.ib_name)?;
        let health = CardHealthSnapshot::read(sysfs.accel_index, module)?;
        verify_pre_open_operational(std::slice::from_ref(&health))?;
        check_not_stopped()?;
        let open = || -> Result<Self> {
            let mut dev = Device::initialize_on(api, images, Some(module))?;
            // Reserve the contiguous lease before allocating large, possibly
            // fragmented data segments. Never truncate their base or length.
            let lease = dev.allocate(c"global_hbm", u64::from(size), PAGE)?;
            let allocation = Arena::hbm(lease.info.device_address, lease.bytes)?.backing();
            let table = dev.allocate(c"hbm_shared", tables_size, PAGE)?;
            let tables = Arena::hbm(table.info.device_address, table.bytes)?.backing();
            if table.info.core_address != tables.address() as u32 {
                return Err("exchange table core address mismatch".into());
            }
            let mut acquired = Session::acquire_dag_on(dev, images, private,
                config.hbm_bytes, shared, None, None)?;
            // The Compact opener also stages and reads back the cursor reset page.
            if compact {
                acquired.0.tx.group_timeout = Some(Duration::from_secs(2));
                acquired.0.rx.group_timeout = Some(Duration::from_secs(2));
            }
            let mut dag = Self::from_acquired(acquired, images)?;
            if compact && dag.mme.as_ref().map(Pair::capabilities) != Some(pair::PROFILE_CAPS | CAP_COMPACT_EARLY_END) {
                return Err("exchange MME capability mismatch".into());
            }
            if dag.session.mme.num_completions != 4 || dag.session.tpc.num_completions != 24 {
                return Err("unexpected exchange cluster completions".into());
            }
            dag.state.add_exchange_storage(allocation,tables,dag.session.shared_span()?,scale)?;
            // The private prefix and command arena are visible to the internal
            // transfer path only. The binder sees just the application buffer.
            dag.session.hbm_segments.extend([allocation, tables]);
            dag.exchange = Some(ExchangeStorage {
                sysfs, ports, health: Some(health.clone()), allocation, tables, scale, saved_monitors: Vec::new(),
            });
            Ok(dag)
        };
        open().map_err(|e| {
            if e.to_string().contains("NOT_DRAINED") {
                println!("{}", crate::runtime::collective::uverbs::format_runner_reset_check(&[health]));
                return e;
            }
            match check_closed(&[health]) {
                Ok(()) => e,
                Err(close) => format!("{e}. {close}").into(),
            }
        })
    }

    /// Application part of this module's NIC lease. Usable as ordinary
    /// resident data before join and between drained group programs.
    pub fn exchange_buffer(&self) -> Result<ResidentBuffer> {
        self.state.check_healthy()?;
        let span = self.state.exchange_hbm.ok_or("session was opened without exchanges")?;
        Ok(ResidentBuffer { owner_id: self.state.owner_id, memory: Memory::Hbm, span })
    }

    pub(in crate::runtime) fn exchange_scale(&self) -> Result<ExchangeScale> {
        Ok(self.exchange.as_ref().ok_or("missing exchange storage")?.scale)
    }

    pub(in crate::runtime) fn check_exchange_capacity(config: DagConfig, bytes: u32, compact: bool,
        scale: ExchangeScale) -> Result<()> {
        lease_size(bytes)?;
        exchange_sizes(config,compact,scale)?;
        Ok(())
    }

    // The reader qualification keeps one ordinary local program and one
    // staged TPC kernel throughout. Reuse the real first-fit allocator.
    // Budget the worst page-aligned loss at the top of the kernel window.
    pub(in crate::runtime) fn check_qualification_pages(config: DagConfig, runs: &[(usize,usize)]) -> Result<()> {
        let bytes = config.shared_bytes.checked_add(COMMAND_POOL).ok_or("shared capacity overflow")?;
        let end = 0x1001_6000_5800_0000u64 - PAGE;
        let base = end.checked_sub(bytes).ok_or("shared capacity underflow")?;
        let mut pool = SharedPool::new(Arena::hbm(base,bytes)?.backing())?;
        let (code,limit) = pool.peek_code()?;
        pool.commit_code(code,limit)?;
        pool.commit_command_slot(0,1,1)?;
        let mut previous = None;
        for (i,&(pages,scratch)) in runs.iter().enumerate() {
            let id = i as u64+2;
            let (first,_) = pool.find_command_slot(pages,false)
                .ok_or_else(|| format!("qualification image {i} needs {pages} free contiguous resident command pages during replacement"))?;
            pool.commit_command_slot(first,pages,id)?;
            if let Some((start,len,old)) = previous { pool.release_command_slot(start,len,old)?; }
            previous = Some((first,pages,id));
            if scratch>0 && pool.find_command_slot(scratch,false).is_none() {
                return Err(format!("qualification trace needs {scratch} extra resident command pages").into());
            }
        }
        Ok(())
    }

    pub(in crate::runtime) fn exchange_info(&self) -> Result<(&CardSysfs, Span, Span)> {
        self.state.check_healthy()?;
        let s = self.exchange.as_ref().ok_or("join requires DagSession::open_exchange")?;
        Ok((&s.sysfs, s.allocation, s.tables))
    }

    pub(in crate::runtime) fn exchange_device(&self) -> &Device { &self.session.dev }

    // Only the qualification binary runs this short local program before
    // join. Bound its PDMA and compute waits too. It uses synchronous staging
    // exclusively, so a failed transfer can retain all backing allocations.
    pub(in crate::runtime) fn qualify_before_join<T>(&mut self, timeout: Duration,
        f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        self.exchange_info()?;
        self.session.compute.group_timeout = Some(timeout);
        self.session.tx.group_timeout = Some(timeout.min(Duration::from_secs(2)));
        self.session.rx.group_timeout = Some(timeout.min(Duration::from_secs(2)));
        let result = f(self);
        if self.state.check_healthy().is_err() {
            let health = self.take_exchange_health()?;
            self.retain_exchange_device();
            println!("{}", crate::runtime::collective::uverbs::format_runner_reset_check(&[health]));
            return Err(format!("NOT_DRAINED before join, mappings retained until process exit: {}",
                result.err().map_or_else(|| "tainted session".into(), |e| e.to_string())).into());
        }
        result
    }

    pub(in crate::runtime) fn join_ready(&mut self, timeout: Duration) -> Result<()> {
        self.exchange_info()?;
        if self.mme.as_ref().is_some_and(|p| p.has_profiles() || p.reports_enabled()) {
            return Err("evict retained profiles and disable MME completion reports before joining".into());
        }
        let storage = self.exchange.as_ref().unwrap();
        let sysfs = &storage.sysfs;
        let health = CardHealthSnapshot::read(sysfs.accel_index,sysfs.module_id)?;
        if Some(&health) != storage.health.as_ref() {
            return Err("module health changed before join".into());
        }
        CardPortSnapshot::verify_non_interference(&storage.ports, &CardPortSnapshot::read(&sysfs.ib_name)?,0)?;
        self.end_uploads()?;
        if self.session.dev.lent.outstanding() {
            return Err("return all pinned upload buffers before joining".into());
        }
        self.check_exchange_idle()?;
        self.session.compute.group_timeout = Some(timeout);
        self.session.tx.group_timeout = Some(Duration::from_secs(2));
        self.session.rx.group_timeout = Some(Duration::from_secs(2));
        Ok(())
    }

    // Called only on terminal NOT_DRAINED after shutting down network links.
    // A late DMA or parked list must never target released SCAL allocations.
    pub(in crate::runtime) fn retain_exchange_device(&mut self) {
        self.state.taint();
        // Do not reconfigure a pair that could still be using its table.
        if let Some(mut pair) = self.mme.take() {
            pair.disable_parallel();
            std::mem::forget(pair);
        }
        self.session.dev.hold();
    }

    pub(in crate::runtime) fn take_exchange_health(&mut self) -> Result<CardHealthSnapshot> {
        self.exchange.as_mut().and_then(|s| s.health.take()).ok_or_else(|| "missing health snapshot".into())
    }

    pub(in crate::runtime) fn exchange_binder(&self) -> Result<(DagBinder<'_>, &[Span])> {
        self.state.check_healthy()?;
        Ok((DagBinder { state: &self.state }, &self.state.data_buffers))
    }

    pub(in crate::runtime) fn plan_exchange(&self, graph: &ExchangeGraph<'_>, layout: ExchangeLayout)
        -> Result<PlannedDag> {
        self.exchange_info()?;
        if graph.nodes.iter().any(|n| n.op.uses_compute_edma()) {
            crate::runtime::edma::verify_cluster(&self.session.dev)?;
        }
        self.state.validate_exchange_bindings(graph)?;
        let input = GraphNodes::plain(&graph.nodes).reusing(&graph.reuse);
        let policy = layout.signaling(self.session.compute.state.sos_num);
        let plan = self.plan_resident(&input,policy,None)?;
        ExchangeGraph::check_submission(&plan.graph)?;
        Ok(plan)
    }

    pub(in crate::runtime) fn stage_exchange(&mut self, plan: PlannedDag) -> Result<ExchangeImage> {
        Ok(ExchangeImage::Resident(Box::new(self.stage_resident(plan,None)?)))
    }

    pub(in crate::runtime) fn exchange_upload(&mut self, span: Span, data: &[u8]) -> Result<()> {
        self.state.check_healthy()?;
        self.state.check_passthrough_upload(span, data)?;
        self.session.upload(span, data).inspect_err(|_| self.state.taint())
    }

    pub(in crate::runtime) fn exchange_download(&mut self, span: Span) -> Result<Vec<u8>> {
        self.state.check_healthy()?;
        self.session.download(span).inspect_err(|_| self.state.taint())
    }

    pub(in crate::runtime) fn exchange_trace_scratch(&self, pages: usize) -> Result<Span> {
        self.state.trace_scratch(pages)
    }

    pub(in crate::runtime) fn exchange_clock(&self) -> Result<crate::scal::TimeSync> {
        crate::runtime::clock::read_clock(&self.session)
    }

    pub(in crate::runtime) fn exchange_workers(&mut self, marked: &Dag,
        slots: &[(usize,packets::dag::WorkerSlot)], clock: crate::runtime::clock::Bracket)
        -> Result<Vec<WorkerInterval>> {
        let (scratch,image) = marked.image();
        sequence::parse_workers(clock,&[],slots,&self.exchange_download(scratch)?,image)
    }

    pub(in crate::runtime) fn check_exchange_idle(&mut self) -> Result<()> {
        self.state.check_healthy()?;
        self.state.clear_carried_idle();
        self.unaudited = 0;
        if self.sync.all_counters() != [0;8] {
            return Err("compute counters not idle".into());
        }
        Ok(())
    }

    pub(in crate::runtime) fn exchange_queue(
        &mut self,
        image: &ExchangeImage,
        override_dag: Option<&Dag>,
    ) -> Result<(ExchangeQueue, Option<[G2cfMmeCtrlV1;2]>)> {
        self.check_exchange_idle()?;
        let before = match image {
            ExchangeImage::Resident(p) => {
                self.validate_for_execution(&[p])?;
                // A reset NOP, if required at cursor wrap, changes the PI.
                // Perform it before encoding and before any NIC is armed.
                self.prepare_mme::<false>(p,None,false,true,&mut RunProfile::default())?
            }
            ExchangeImage::Fixed(_) if self.mme.is_none() => None,
            _ => return Err("inconsistent exchange MME owner".into()),
        };
        let dag = override_dag.unwrap_or_else(|| image.graph());
        let port = &self.session.compute;
        let batches = dag.exchange_batches(port.builder()?,port.info.index,port.completion(),
            [self.session.mme.num_completions,self.session.tpc.num_completions],port.state.sos_num)?;
        let queue = ExchangeQueue::new(port.state,port.info.current_pi,port.info.submission_alignment,
            batches,dag.increments())?;
        if dag.edma_counters()[1] != 0 {
            let storage = self.exchange.as_mut().ok_or("missing exchange storage")?;
            storage.saved_monitors = self.sync.save_exchange_monitors()?;
        }
        self.sync.configure(&self.session.dev.api, dag.configuration())?;
        Ok((queue,before))
    }

    pub(in crate::runtime) fn stage_exchange_span_markers(&mut self, base: &Dag) -> Result<(Dag, crate::scal::TimeSync)> {
        let scratch = self.exchange_trace_scratch(Dag::EXCHANGE_SPAN_PAGES)?;
        let marked = base.exchange_span_markers(scratch)?;
        let (span, image) = marked.image();
        self.exchange_upload(span, image)?;
        if self.exchange_download(span)? != image {
            return Err("exchange span marker staging mismatch".into());
        }
        let before = self.exchange_clock()?;
        Ok((marked, before))
    }

    pub(in crate::runtime) fn read_exchange_span_markers(
        &mut self,
        marked: &Dag,
        before: &crate::scal::TimeSync,
    ) -> Result<(u64, (u32, u32))> {
        let after = self.exchange_clock()?;
        let clock = crate::runtime::clock::Bracket::new(before, &after)?;
        let (span, expected) = marked.image();
        let raw = self.exchange_download(span)?;
        parse_exchange_span(clock, &raw, expected)
    }

    pub(in crate::runtime) fn submit_exchange(&mut self, queue: &mut ExchangeQueue,
        active: &mut Option<u64>) -> Result<bool> {
        queue.try_publish(&mut self.session.compute,&self.session.dev,active)
    }

    pub(in crate::runtime) fn poll_exchange(&mut self, target: u64, timeout: Duration, drain: bool) -> Result<bool> {
        self.session.compute.poll_group(&self.session.dev,target,timeout,
            || if drain { Ok(()) } else { check_not_stopped() })
    }

    pub(in crate::runtime) fn verify_exchange(&self, target: u64, dag: &Dag,
        before: Option<[G2cfMmeCtrlV1;2]>) -> Result<()> {
        if self.session.compute.state.current_value != target {
            return Err("unexpected compute CG after exchange".into());
        }
        check_sobs(self.sync.all_counters(),dag.exchange_counters())?;
        if dag.edma_counters()[1] != 0 {
            self.sync.check_exchange_monitors()?;
        }
        match (&self.mme,before) {
            (Some(mme),Some(start)) => {
                pair::check_dag_counters(start,mme.read()?,dag.compact_plan(),dag.stock_mme_wds())?;
            }
            (None,None) if !dag.uses_compact_mme() => {}
            _ => return Err("missing exchange MME progress baseline".into()),
        }
        Ok(())
    }

    pub(in crate::runtime) fn clear_exchange_compute(&self, dag: &Dag) -> Result<()> {
        if dag.edma_workers() != 0 {
            self.sync.clear_compute(&self.session.dev.api, dag.edma_counters()[1] != 0)?;
        } else {
            self.sync.clear_pair(&self.session.dev.api)?;
        }
        let restore = if dag.edma_counters()[1] != 0 {
            &self.exchange.as_ref().ok_or("missing exchange storage")?.saved_monitors
        } else {
            &self.state.monitor_config
        };
        self.sync.configure(&self.session.dev.api, restore)
    }
}

/// Decode and strictly verify the 2-page MME CP0 entry/exit scratch buffer.
///
/// Requires exact 2-page length, zero modification to every guard byte outside
/// the two 4-byte timestamp slots (`EXCHANGE_SPAN_ENTRY_OFFSET` and
/// `EXCHANGE_SPAN_EXIT_OFFSET`), non-zero lifted 50 MHz ticks inside `clock`,
/// and strictly positive forward elapsed span (`exit > entry`).
pub(in crate::runtime) fn parse_exchange_span(
    clock: crate::runtime::clock::Bracket,
    raw: &[u8],
    expected: &[u8],
) -> Result<(u64, (u32, u32))> {
    let want_len = Dag::EXCHANGE_SPAN_PAGES * PAGE as usize;
    if raw.len() != want_len || expected.len() != want_len {
        return Err("exchange span marker size mismatch".into());
    }
    let entry_off = Dag::EXCHANGE_SPAN_ENTRY_OFFSET;
    let exit_off = Dag::EXCHANGE_SPAN_EXIT_OFFSET;
    if raw[..entry_off] != expected[..entry_off]
        || raw[entry_off + 4..exit_off] != expected[entry_off + 4..exit_off]
        || raw[exit_off + 4..] != expected[exit_off + 4..]
    {
        return Err("exchange span marker guard or command bytes changed".into());
    }
    let entry_raw = u32::from_le_bytes(raw[entry_off..entry_off + 4].try_into()?);
    let exit_raw = u32::from_le_bytes(raw[exit_off..exit_off + 4].try_into()?);
    let entry = clock.lift(entry_raw)?;
    let exit = clock.lift(exit_raw)?;
    let span = exit.wrapping_sub(entry);
    if entry == 0 || exit == 0 || span == 0 || span >= 1 << 63 {
        return Err("missing or non-monotonic exchange entry/exit timestamps".into());
    }
    Ok((span, (entry_raw, exit_raw)))
}

#[cfg(test)]
mod tests {
    use super::*;
    mod sram;
    use crate::runtime::collective::prog_exchange::session::{COMMAND_BASE,SHARED};
    use crate::{
        kernel::Kernel,
        packets::dag::{ExchangePlan, ExchangeStepSpec},
        tpc::native::{Plan,Pointwise},
    };
    use g2cf_proto::network::sm2::SM2_BASE_64;

    const BASE: u64 = 0x1001_6000_0000_0000;
    fn span(off: u64, len: u64) -> Span {
        Arena::hbm(BASE+off,len).unwrap().backing()
    }

    fn state() -> Result<(ResidentState,SyncPool,Span,Span)> {
        let pool = SyncPool::new(SM2_BASE_64,512,8,640,24)?;
        let shared = span(0x5000_0000,(2<<20)+2*PAGE);
        let tables = span(0x5100_0000,COMMAND_BASE);
        let state = ResidentState::from_pools(span(0x7000_0000,H6_BYTES),
            &[span(2<<30,6<<30),span(12<<30,6<<30)], crate::arena::SRAM_BYTES, shared,&pool,false)?;
        Ok((state,pool,shared,tables))
    }

    #[test]
    fn large_group_stock_and_compact_check_tables_shared_limit_lease_and_replacement() -> Result<()> {
        use ExchangeScale::*;
        for (scale,table_mib) in [(Standard,8),(QualifyFiveToEight,16)] {
            for (compact,setup) in [(false,2*PAGE),(true,3*PAGE)] {
                let limit = ((128-table_mib-24)<<20)-setup;
                let config = DagConfig {shared_bytes:limit,..Default::default()};
                let (private,bytes) = exchange_sizes(config,compact,scale)?;
                assert_eq!(scale.table_bytes(),table_mib<<20);
                assert_eq!(scale.table_bytes()+bytes,128<<20);
                assert!(exchange_sizes(DagConfig {shared_bytes:limit+PAGE,..config},compact,scale).is_err());
                assert!(DagSession::check_exchange_capacity(config,u32::MAX-4095,compact,scale).is_err());
                let pool = SyncPool::new(SM2_BASE_64,512,8,640,24)?;
                let allocation = span(0x4000_0000,2<<20);
                let tables = span(0x5000_0000,scale.table_bytes());
                let shared = span(0x5000_0000+scale.table_bytes(),bytes);
                let mut state = ResidentState::from_pools(span(0x7000_0000,private),
                    &[span(2<<30,1<<30)],crate::arena::SRAM_BYTES,shared,&pool,compact)?;
                assert!(state.add_exchange_storage(allocation,span(0x5000_0000,scale.table_bytes()-PAGE),
                    shared,scale).is_err());
                assert!(state.add_exchange_storage(allocation,span(0x5000_0000+PAGE,scale.table_bytes()),
                    shared,scale).is_err());
                state.add_exchange_storage(allocation,tables,shared,scale)?;
            }
        }
        let cfg = DagConfig::default();
        DagSession::check_qualification_pages(cfg,&[(3000,0),(3000,0),(3000,10)])?;
        let err = DagSession::check_qualification_pages(cfg,&[(3200,0),(3200,0)]).unwrap_err();
        assert!(err.to_string().contains("resident command pages"));
        assert!(DagSession::check_qualification_pages(cfg,&[(3200,3200)]).is_err());
        Ok(())
    }

    #[test]
    fn resident_exchange_uses_long_command_runs_and_one_cumulative_table() -> Result<()> {
        use crate::{packets::dag::{CompactTrain,EdmaTransfer},tpc::Element};
        use g2cf_mme_desc::Input;
        let pool = SyncPool::new(SM2_BASE_64,512,8,640,24)?;
        let allocation = span(0x4000_0000,2<<20);
        let m = ExchangeMemory::offline(allocation)?;
        let tables = span(0x5000_0000,COMMAND_BASE);
        let mut specs=vec![];
        for k in 0..145 {
            let tx=m.hbm.subspan(k*4096,2048)?;
            let rx=m.hbm.subspan(k*4096+2048,2048)?;
            specs.push(ExchangeStepSpec::all_gather(vec![tx;2],vec![vec![None,Some(rx)],vec![Some(rx),None]]));
        }
        let plan=ExchangePlan::build(&[0,1],&specs,&[m.dummy_tx;2],&[m.dummy_rx;2],0)?;
        for routed in [false,true] {
            let shared = span(0x5100_0000,(24<<20)+if routed {3*PAGE} else {2*PAGE});
            let private = span(0x7000_0000,H6_BYTES+if routed {COMPACT_RESERVE_BYTES} else {0});
            let mut state = ResidentState::from_pools(private,&[span(2<<30,1<<30)],
                crate::arena::SRAM_BYTES,shared,&pool,routed)?;
            state.add_exchange_storage(allocation,tables,shared,ExchangeScale::Standard)?;
            let input = state.alloc_data(Memory::Hbm,2048,128)?.span();
            let b = state.alloc_data(Memory::Hbm,8192,128)?.span();
            let out = state.alloc_data(Memory::Hbm,145*2048,128)?.span();
            let routes = routed.then(|| state.alloc_compact_routes(1024)).transpose()?;
            let mut nodes=vec![];
            for k in 0..145 {
                let offset=k as u64*4096;
                let tx=m.hbm.subspan(offset,2048)?;
                let rx=m.hbm.subspan(offset+2048,2048)?;
                let dst=out.subspan(offset/2,2048)?;
                let reader=if let Some(routes)=&routes {
                    Operation::CompactMme(CompactTrain::packed(64,64,16,1,&[(1,Input::Bf16)],
                        rx,b,1,dst,routes.span().subspan(k as u64*4,4)?)?)
                } else { Operation::Edma(EdmaTransfer::linear(rx,dst,2048,Element::Bf16)?) };
                let i=nodes.len();
                nodes.push(Node {op:Operation::Edma(EdmaTransfer::linear(input,tx,2048,Element::Bf16)?),
                    after:i.checked_sub(1).into_iter().collect()});
                nodes.push(Node {op:Operation::ExternalSignal(plan.signal_op(0,k)?),after:vec![i]});
                nodes.push(Node {op:Operation::ExternalWait(plan.wait_op(0,k)?),after:vec![i+1]});
                nodes.push(Node {op:reader,after:vec![i+2]});
            }
            let last=nodes.len()-1;
            plan.append_closing_nodes(0,&mut nodes,vec![last])?;
            for layout in [ExchangeLayout::Plain,ExchangeLayout::Mixed,ExchangeLayout::Tiled] {
                let (first,pages,dag,id)=state.plan_dag_with_sharing(&GraphNodes::plain(&nodes),&pool,
                    layout.signaling(128),true,EarlyEnd::WhereFaster)?;
                assert!(pages>256 && dag.increments()>128);
                assert_eq!(dag.edma_counter(),if routed {725} else {1450});
                assert_eq!(dag.external_exchanges(),146);
                if routed {
                    let table=dag.compact_plan().unwrap();
                    assert!(!table.resets_wd_seq);
                    assert_eq!(table.compact_wds,145);
                }
                ExchangeGraph::check_submission(&dag)?;
                let program=state.commit_prepared_with_table(first,pages,dag,id)?;
                state.validate_prepared(&program)?;
                state.release_prepared(program)?;
            }
        }
        Ok(())
    }

    #[test]
    fn routed_exchange_replacement_holds_the_original_table_until_last_release() -> Result<()> {
        use crate::packets::dag::CompactTrain;
        use g2cf_mme_desc::Input;
        let pool = SyncPool::new(SM2_BASE_64,512,8,640,24)?;
        let shared = span(0x5100_0000,(24<<20)+3*PAGE);
        let private = span(0x7000_0000,H6_BYTES+COMPACT_RESERVE_BYTES);
        let mut s = ResidentState::from_pools(private,&[span(2<<30,1<<30)],
            crate::arena::SRAM_BYTES,shared,&pool,true)?;
        let allocation = span(0x4000_0000,2<<20);
        let tables = span(0x5000_0000,COMMAND_BASE);
        assert!(s.add_exchange_storage(private,tables,shared,ExchangeScale::Standard).is_err());
        s.add_exchange_storage(allocation,tables,shared,ExchangeScale::Standard)?;
        let m = ExchangeMemory::offline(allocation)?;
        let tx = m.hbm.subspan(0,8192)?;
        let rx = m.hbm.subspan(8192,8192)?;
        let step = ExchangeStepSpec::all_gather(vec![tx;2],vec![vec![None,Some(rx)],vec![Some(rx),None]]);
        let plan = ExchangePlan::build(&[0,1],&[step],&[m.dummy_tx;2],&[m.dummy_rx;2],0)?;
        let data = s.alloc_data(Memory::Hbm,24576,128)?.span();
        let routes = s.alloc_compact_routes(128)?.span();
        let train = |src,dst,offset| -> Result<_> {
            Ok(Operation::CompactMme(CompactTrain::packed(64,64,16,4,&[(4,Input::Bf16)],
                src,data.subspan(0,8192)?,1,dst,routes.subspan(offset,16)?)?))
        };
        let mut nodes = vec![
            Node {op:train(data.subspan(8192,8192)?,tx,0)?,after:vec![]},
            Node {op:Operation::ExternalSignal(plan.signal_op(0,0)?),after:vec![0]},
            Node {op:Operation::ExternalWait(plan.wait_op(0,0)?),after:vec![1]},
            Node {op:train(rx,data.subspan(16384,8192)?,16)?,after:vec![2]},
        ];
        plan.append_closing_nodes(0,&mut nodes,vec![3])?;
        let graph = ExchangeGraph {plan:&plan,nodes,buffers:vec![data,tx,rx,routes],reuse:vec![],kernels:vec![]};
        s.validate_exchange_bindings(&graph)?;
        graph.validate(0,m)?;
        let prepare = |state:&mut ResidentState| -> Result<PreparedDag> {
            let (first,pages,dag,id) = state.plan_dag_with_sharing(
                &GraphNodes::plain(&graph.nodes),&pool,ExchangeLayout::Tiled.signaling(128),
                true,EarlyEnd::WhereFaster)?;
            ExchangeGraph::check_submission(&dag)?;
            state.commit_prepared_with_table(first,pages,dag,id)
        };
        let first = prepare(&mut s)?;
        let second = prepare(&mut s)?;
        let key = first.compact_table_id.ok_or("missing table")?;
        assert_eq!(second.compact_table_id,Some(key));
        assert_ne!(first.first_page,second.first_page);
        assert_eq!(s.release_prepared(first)?,None);
        s.validate_prepared(&second)?;
        assert_eq!(s.release_prepared(second)?,Some(key));
        Ok(())
    }

    #[test]
    fn prefix_commands_and_code_are_never_data() -> Result<()> {
        assert!(lease_size(0).is_err());
        assert!(lease_size(4095).is_err());
        assert!(lease_size(u32::MAX-4095).is_err());
        assert_eq!(lease_size(4096)?,(PREFIX+4096) as u32);
        let (mut s,_,shared,tables) = state()?;
        let lease = span(0x4000_0000,2<<20);
        for bad in [span(0,2<<20),span(2<<30,2<<20),tables,shared] {
            assert!(s.add_exchange_storage(bad,tables,shared,ExchangeScale::Standard).is_err());
        }
        assert!(s.add_exchange_storage(lease,span(0x5000_0000,SHARED),shared,ExchangeScale::Standard).is_err());
        s.add_exchange_storage(lease,tables,shared,ExchangeScale::Standard)?;
        let mut buffer = ResidentBuffer {owner_id:s.owner_id, memory:Memory::Hbm,
            span:s.exchange_hbm.unwrap()};
        assert_eq!(s.check_data_transfer(buffer,0,256)?.address(),lease.address()+PREFIX);
        assert!(s.check_data_transfer(buffer,buffer.bytes()-1,2).is_err());
        for private in [tables,lease,shared,s.h6_reserved] {
            buffer.span = private;
            assert!(s.check_data_transfer(buffer,0,256).is_err());
        }
        assert!(s.add_exchange_storage(lease,tables,shared,ExchangeScale::Standard).is_err());
        Ok(())
    }

    #[test]
    fn resident_tpc_replay_with_small_lease_and_large_segmented_data() -> Result<()> {
        let copy = Plan {kernel:Pointwise::Bf16Copy,unroll:1};
        let text = copy.emit()?;
        let kernel = copy.authenticate(Kernel::binary(&text)?)?;
        for n in [2usize,4] {
            let modules: Vec<_> = (0..n as u8).collect();
            let allocation = span(0x4000_0000,2<<20);
            let m = ExchangeMemory::offline(allocation)?;
            let tx = m.hbm.subspan(0,256)?;
            let rx = m.hbm.subspan(256,256*(n-1) as u64)?;
            let mut recv = vec![vec![None;n];n];
            for (dst,row) in recv.iter_mut().enumerate() {
                for (i,src) in (0..n).filter(|&c| c != dst).enumerate() {
                    row[src] = Some(rx.subspan(i as u64*256,256)?);
                }
            }
            let plan = ExchangePlan::build(&modules,&[ExchangeStepSpec::all_gather(vec![tx;n],recv.clone())],
                &vec![m.dummy_tx;n], &vec![m.dummy_rx;n],0)?;
            let mut graphs = vec![];
            let mut dags = vec![];
            let mut resident = vec![];
            let mut local = vec![];
            for c in 0..n {
                let (mut s,pool,shared,tables) = state()?;
                s.add_exchange_storage(allocation,tables,shared,ExchangeScale::Standard)?;
                assert_eq!(s.hbm.capacity(),12<<30);
                // Occupy one whole segment. The second is entirely above 4 GiB.
                let weights = s.alloc_data(Memory::Hbm,6<<30,PAGE)?;
                let input = s.alloc_data(Memory::Hbm,256,128)?.span;
                let output = s.alloc_data(Memory::Hbm,rx.bytes(),128)?.span;
                assert_eq!(input.address(),BASE+(12<<30));
                assert!(s.check_data_transfer(weights,5<<30,256).is_ok());
                let (window,limit) = s.shared.peek_code()?;
                let staged = s.commit_staged_kernel(window,limit,&kernel)?;
                assert!(!m.hbm.overlaps(staged.span));
                let tile = |from: Span,to: Span| -> Result<Node> {
                    let rows = u32::try_from(from.bytes()/256)?;
                    let binder = DagBinder {state:&s};
                    let op = Operation::Tpc(binder.tpc_launch(staged,&kernel,
                        &[Tensor::dense(from,&[128,rows])?,Tensor::dense(to,&[128,rows])?],&[],
                        IndexSpace {base:[0;5],grid:[1,rows,1,1,1],box_size:[1;5],first_tpc:0},
                        Cache::Prefetch)?);
                    Ok(Node {op,after:vec![]})
                };
                let producer = tile(input,tx)?;
                let mut reader = tile(rx,output)?;
                reader.after = vec![2];
                let ordinary = super::super::tests::prepare_offline(&mut s,std::slice::from_ref(&producer))?;
                let mut nodes = vec![producer,
                    Node {op:Operation::ExternalSignal(plan.signal_op(c,0)?),after:vec![0]},
                    Node {op:Operation::ExternalWait(plan.wait_op(c,0)?),after:vec![1]}, reader];
                plan.append_closing_nodes(c,&mut nodes,vec![3])?;
                let mut graph = ExchangeGraph {plan:&plan,nodes,buffers:s.data_buffers.clone(),
                    reuse:vec![],kernels:vec![]};
                graph.validate(c,m)?;
                let commands = span(0x5300_0000,1<<20);
                assert!(!ordinary.command_span().overlaps(commands));
                let dag = ExchangeGraph::check_limits(s.compile_exchange(&graph,commands,&pool,ExchangeLayout::Plain)?)?;
                graph.buffers.push(m.dummy_tx);
                assert!(s.compile_exchange(&graph,commands,&pool,ExchangeLayout::Plain).is_err());
                graph.buffers.pop();
                graph.kernels.push((commands,&kernel));
                assert!(s.compile_exchange(&graph,commands,&pool,ExchangeLayout::Plain).is_err());
                graph.kernels.clear();
                for bad_rx in [false,true] {
                    let mut sends = vec![tx;n];
                    let mut dest = recv.clone();
                    if bad_rx { dest[c][(c+1)%n] = Some(output.subspan(0,256)?); }
                    else { sends[c] = input; }
                    let bad = ExchangePlan::build(&modules,&[ExchangeStepSpec::all_gather(sends,dest)],
                        &vec![m.dummy_tx;n],&vec![m.dummy_rx;n],0)?;
                    let mut nodes = vec![
                        Node {op:Operation::ExternalSignal(bad.signal_op(c,0)?),after:vec![]},
                        Node {op:Operation::ExternalWait(bad.wait_op(c,0)?),after:vec![0]}];
                    bad.append_closing_nodes(c,&mut nodes,vec![1])?;
                    let bad_graph = ExchangeGraph {plan:&bad,nodes,buffers:s.data_buffers.clone(),
                        reuse:vec![],kernels:vec![]};
                    bad.validate_dag(c,&bad_graph.nodes)?;
                    assert!(bad_graph.validate(c,m).is_err());
                }
                local.push((s,ordinary));
                dags.push(dag);
                graphs.push(graph);
                resident.push(vec![(input,vec![c as u8+1;256]),(output,vec![0xa5;rx.bytes() as usize])]);
            }
            let mut wire = vec![vec![0;m.hbm.bytes() as usize];n];
            assert_eq!(ExchangeGraph::replay_bound(&graphs,&vec![m;n],&mut wire,&dags,&mut resident)?,vec![2;n]);
            for (dst,(s,program)) in local.iter().enumerate() {
                s.validate_prepared(program)?;
                assert!(s.validate_prepared(&local[(dst+1)%n].1).is_err());
                for (i,src) in (0..n).filter(|&c| c!=dst).enumerate() {
                    assert_eq!(resident[dst][1].1[256*i..][..256],[src as u8+1;256]);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn parse_exchange_span_verifies_wrap_order_and_guard_bytes() -> Result<()> {
        use crate::runtime::clock::Bracket;
        let len = Dag::EXCHANGE_SPAN_PAGES * PAGE as usize;
        let expected = vec![0x00u8; len];
        let mut raw = expected.clone();
        // Zero timestamps rejected.
        assert!(parse_exchange_span(Bracket::wrap_fixture(), &raw, &expected).is_err());

        // Wrap across u32::MAX with exact positive span.
        let entry_raw = u32::MAX - 3;
        let exit_raw = 5u32;
        raw[Dag::EXCHANGE_SPAN_ENTRY_OFFSET..][..4].copy_from_slice(&entry_raw.to_le_bytes());
        raw[Dag::EXCHANGE_SPAN_EXIT_OFFSET..][..4].copy_from_slice(&exit_raw.to_le_bytes());
        let (span, pair) = parse_exchange_span(Bracket::wrap_fixture(), &raw, &expected)?;
        assert_eq!(span, 9);
        assert_eq!(pair, (entry_raw, exit_raw));

        // Equal or reversed timestamps rejected.
        let mut bad = expected.clone();
        bad[Dag::EXCHANGE_SPAN_ENTRY_OFFSET..][..4].copy_from_slice(&100u32.to_le_bytes());
        bad[Dag::EXCHANGE_SPAN_EXIT_OFFSET..][..4].copy_from_slice(&100u32.to_le_bytes());
        assert!(parse_exchange_span(Bracket::wrap_fixture(), &bad, &expected).is_err());
        bad[Dag::EXCHANGE_SPAN_EXIT_OFFSET..][..4].copy_from_slice(&99u32.to_le_bytes());
        assert!(parse_exchange_span(Bracket::wrap_fixture(), &bad, &expected).is_err());

        // Any guard or command byte mutation across both pages is rejected.
        for pos in [
            0usize,
            Dag::EXCHANGE_SPAN_ENTRY_OFFSET - 1,
            Dag::EXCHANGE_SPAN_ENTRY_OFFSET + 4,
            Dag::EXCHANGE_SPAN_EXIT_OFFSET - 1,
            Dag::EXCHANGE_SPAN_EXIT_OFFSET + 4,
            PAGE as usize - 1,
            PAGE as usize,
            len - 1,
        ] {
            raw[pos] ^= 1;
            assert!(
                parse_exchange_span(Bracket::wrap_fixture(), &raw, &expected).is_err(),
                "guard mutation at byte {pos} must fail"
            );
            raw[pos] ^= 1;
        }
        // Wrong buffer size rejected.
        assert!(parse_exchange_span(Bracket::wrap_fixture(), &raw[..PAGE as usize], &expected).is_err());
        Ok(())
    }

    #[test]
    fn exchange_span_markers_cover_tpc_edma_compact_and_multi_window_dags() -> Result<()> {
        use crate::{
            packets::{Ccb, Completion, Group, dag::{CompactTrain, EdmaTransfer}},
            tpc::Element,
        };
        use g2cf_mme_desc::Input;
        let pool = SyncPool::new(SM2_BASE_64, 512, 8, 640, 24)?;
        let allocation = span(0x4000_0000, 2 << 20);
        let m = ExchangeMemory::offline(allocation)?;
        let tables = span(0x5000_0000, COMMAND_BASE);
        let scratch = span(0x57f0_0000, Dag::EXCHANGE_SPAN_PAGES as u64 * PAGE);
        let cg = Completion { index: 1, tdr: true, force_order_inc: 1 };

        // 1. Multi-window joined eDMA (135 steps > 128 credits) and Compact MME tiled.
        let mut specs = vec![];
        for k in 0..135 {
            let tx = m.hbm.subspan(k * 4096, 2048)?;
            let rx = m.hbm.subspan(k * 4096 + 2048, 2048)?;
            specs.push(ExchangeStepSpec::all_gather(
                vec![tx; 2],
                vec![vec![None, Some(rx)], vec![Some(rx), None]],
            ));
        }
        let plan = ExchangePlan::build(&[0, 1], &specs, &[m.dummy_tx; 2], &[m.dummy_rx; 2], 0)?;
        for routed in [false, true] {
            let shared = span(0x5100_0000, (24 << 20) + if routed { 3 * PAGE } else { 2 * PAGE });
            let private = span(0x7000_0000, H6_BYTES + if routed { COMPACT_RESERVE_BYTES } else { 0 });
            let mut st = ResidentState::from_pools(
                private,
                &[span(2 << 30, 1 << 30)],
                crate::arena::SRAM_BYTES,
                shared,
                &pool,
                routed,
            )?;
            st.add_exchange_storage(allocation, tables, shared, ExchangeScale::Standard)?;
            let input = st.alloc_data(Memory::Hbm, 2048, 128)?.span();
            let b = st.alloc_data(Memory::Hbm, 8192, 128)?.span();
            let out = st.alloc_data(Memory::Hbm, 135 * 2048, 128)?.span();
            let routes = routed.then(|| st.alloc_compact_routes(1024)).transpose()?;
            let mut nodes = vec![];
            for k in 0..135 {
                let offset = k as u64 * 4096;
                let tx = m.hbm.subspan(offset, 2048)?;
                let rx = m.hbm.subspan(offset + 2048, 2048)?;
                let dst = out.subspan(offset / 2, 2048)?;
                let reader = if let Some(routes) = &routes {
                    Operation::CompactMme(CompactTrain::packed(
                        64, 64, 16, 1, &[(1, Input::Bf16)], rx, b, 1, dst,
                        routes.span().subspan(k as u64 * 4, 4)?,
                    )?)
                } else {
                    Operation::Edma(EdmaTransfer::linear(rx, dst, 2048, Element::Bf16)?)
                };
                let i = nodes.len();
                nodes.push(Node {
                    op: Operation::Edma(EdmaTransfer::linear(input, tx, 2048, Element::Bf16)?),
                    after: i.checked_sub(1).into_iter().collect(),
                });
                nodes.push(Node { op: Operation::ExternalSignal(plan.signal_op(0, k)?), after: vec![i] });
                nodes.push(Node { op: Operation::ExternalWait(plan.wait_op(0, k)?), after: vec![i + 1] });
                nodes.push(Node { op: reader, after: vec![i + 2] });
            }
            let last = nodes.len() - 1;
            plan.append_closing_nodes(0, &mut nodes, vec![last])?;
            let (_, _, dag, _) = st.plan_dag_with_sharing(
                &GraphNodes::plain(&nodes),
                &pool,
                ExchangeLayout::Tiled.signaling(128),
                true,
                EarlyEnd::WhereFaster,
            )?;

            // Refusals: wrong size, misaligned, overlapping, wrong ARC region.
            assert!(dag.exchange_span_markers(span(0x57f0_0000, PAGE)).is_err());
            assert!(dag.exchange_span_markers(span(0x57f0_0100, 2 * PAGE)).is_err());
            assert!(dag.exchange_span_markers(dag.image().0.subspan(0, 2 * PAGE)?).is_err());
            assert!(dag.exchange_span_markers(span(0x6000_0000, 2 * PAGE)).is_err());

            let marked = dag.exchange_span_markers(scratch)?;
            assert_eq!(marked.image().1.len(), Dag::EXCHANGE_SPAN_PAGES * PAGE as usize);
            assert_eq!(marked.increments(), dag.increments() + 2);
            assert_eq!(marked.exchange_counters(), dag.exchange_counters());
            assert_eq!(marked.external_exchanges(), dag.external_exchanges());
            assert_eq!(marked.stock_mme_wds(), dag.stock_mme_wds());
            assert_eq!(
                marked.compact_plan().map(|p| (p.compact_wds, p.total_mme_wds, p.resets_wd_seq)),
                dag.compact_plan().map(|p| (p.compact_wds, p.total_mme_wds, p.resets_wd_seq))
            );
            // Multi-window CCB encoding and full scheduler packet verification succeed.
            let batches = marked.exchange_batches(Ccb::new(0, 256, 64)?, 1, cg, [4, 24], 128)?;
            assert!(batches.len() > 1);
            marked.check_exchange_batches(&batches, 0, 1, cg)?;

            // Decode exact entry and exit MME CP0 lists.
            let (entry, exit) = marked.exchange_span_boundary_lists()?;
            assert_eq!(entry.group, Group::Mme);
            assert!(entry.contexts.is_empty() && entry.programs.len() == 2);
            let entry_addr = scratch.address() + Dag::EXCHANGE_SPAN_ENTRY_OFFSET as u64;
            assert_eq!(
                entry.programs[0][0],
                vec![0, 0x8310_0000, entry_addr as u32, (entry_addr >> 32) as u32]
            );
            let nop = crate::packets::qman_nop();
            assert_eq!(entry.programs[1][0], [nop, nop].concat());

            assert_eq!(exit.group, Group::Mme);
            assert!(exit.contexts.is_empty() && exit.programs.len() == 2);
            let exit_addr = scratch.address() + Dag::EXCHANGE_SPAN_EXIT_OFFSET as u64;
            let expected_gates = dag.exchange_counters().iter().filter(|&&c| c > 0).count();
            assert_eq!(exit.programs[0][0].len(), expected_gates * 6 + 4);
            assert_eq!(exit.programs[1][0].len(), exit.programs[0][0].len());
            assert_eq!(
                &exit.programs[0][0][expected_gates * 6..],
                &[0, 0xa310_0000, exit_addr as u32, (exit_addr >> 32) as u32]
            );
        }

        // 2. Non-exchange ordinary DAG is refused by exchange_span_markers.
        let (mut st, _pool, shared, tables) = state()?;
        st.add_exchange_storage(allocation, tables, shared, ExchangeScale::Standard)?;
        let copy = Plan { kernel: Pointwise::Bf16Copy, unroll: 1 };
        let text = copy.emit()?;
        let kernel = copy.authenticate(Kernel::binary(&text)?)?;
        let (window, limit) = st.shared.peek_code()?;
        let staged = st.commit_staged_kernel(window, limit, &kernel)?;
        let src = st.alloc_data(Memory::Hbm, 256, 128)?.span();
        let dst = st.alloc_data(Memory::Hbm, 256, 128)?.span();
        let op = Operation::Tpc(DagBinder { state: &st }.tpc_launch(
            staged,
            &kernel,
            &[Tensor::dense(src, &[128, 1])?, Tensor::dense(dst, &[128, 1])?],
            &[],
            IndexSpace { base: [0; 5], grid: [1; 5], box_size: [1; 5], first_tpc: 0 },
            Cache::Prefetch,
        )?);
        let ordinary = super::super::tests::prepare_offline(&mut st, &[Node { op, after: vec![] }])?;
        assert!(ordinary.graph.exchange_span_markers(scratch).is_err());
        Ok(())
    }
}
