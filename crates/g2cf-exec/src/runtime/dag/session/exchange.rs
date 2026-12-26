// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exchange-capable stock sessions. The group borrows the normal allocator,
//! kernel bindings, stream cursor and completion state from each owned session.
use super::*;
use crate::runtime::collective::{
    ExchangeGraph, ExchangeMemory,
    nic_card::{check_not_stopped, load_verified_api, verify_prog_environment},
    prog_exchange::{check_closed, session::{PREFIX, SHARED}},
    uverbs::{CardHealthSnapshot, CardPortSnapshot, CardSysfs, discover_cards_sysfs, verify_pre_open_operational},
};
use g2cf_proto::network::wtd::safe_hbm_pool;

pub(super) struct ExchangeStorage {
    sysfs: CardSysfs,
    ports: CardPortSnapshot,
    health: Option<CardHealthSnapshot>,
    allocation: Span,
    tables: Span,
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

impl ResidentState {
    fn add_exchange_storage(&mut self, allocation: Span, tables: Span, shared: Span) -> Result<()> {
        let memory = ExchangeMemory::offline(allocation)?;
        let mut regions = self.hbm.segment_spans();
        // Arena checks the full 64-bit user aperture. NIC safety additionally
        // excludes the first 128 MiB even for ordinary compute allocations.
        let first_safe = (u64::from(g2cf_proto::mme_indirect::G2CF_HBM_VA_PREFIX_VAL) << 32)
            | u64::from(g2cf_proto::network::wtd::HBM_SAFE_MIN_LO);
        if self.h6_reserved.address() < first_safe || regions.iter().any(|s| s.address() < first_safe) {
            return Err("resident HBM overlaps the reserved prefix".into());
        }
        regions.extend([self.h6_reserved, self.sram_backing, shared, allocation, tables]);
        if self.exchange_hbm.is_some() || self.compact.is_some() || !Span::disjoint(&regions)
            || !self.sram_backing.contains(memory.sram) || tables.bytes() != SHARED
            || !tables.address().is_multiple_of(PAGE)
            || !Session::dag_shared_mapping(tables.address() as u32, SHARED)
            || !safe_hbm_pool(tables.address() as u32, (tables.address() >> 32) as u32, SHARED as u32)
        {
            return Err("invalid or overlapping exchange arenas".into());
        }
        self.data_buffers.push(memory.hbm);
        self.exchange_hbm = Some(memory.hbm);
        Ok(())
    }

    fn compile_exchange(&self, graph: &ExchangeGraph<'_>, commands: Span, pool: &SyncPool, tiled: bool) -> Result<Dag> {
        self.check_healthy()?;
        if graph.buffers.iter().any(|&b| !self.data_buffers.iter().any(|s| s.contains(b)))
            || graph.kernels.iter().any(|&(span,k)| !self.staged_kernels.iter().any(|s|
                s.span == span && s.digest == k.digest() && s.needs_h6 == k.needs_h6()))
        {
            return Err("exchange requires resident data and staged kernels on this card".into());
        }
        let kernels: Vec<_> = self.staged_kernels.iter().map(|k| k.binding()).collect();
        let proof = self.h6_verified.as_ref().map(|p| (p,self.h6_reserved));
        let policy = if tiled {
            Signaling::Fused { table: None, depth: 0, policy: Fusion::TiledMixed }
        } else { Signaling::PerNode };
        Ok(Dag::compile(&GraphNodes::plain(&graph.nodes).reusing(&graph.reuse),
            &graph.buffers, commands, &kernels, pool, proof, policy)?)
    }
}

impl DagSession {
    /// Open a stock compute session on one explicit module with the pinned
    /// exchange image and compute-net configuration. The normal 64-bit data
    /// capacity is independent of the additional page-aligned exchange HBM
    /// (plus a private 1 MiB prefix) and 32 MiB shared command arena.
    ///
    /// Requires the normal exclusive device lease for every selected card.
    /// At most 96 MiB minus two setup pages remain for shared commands and code.
    /// Hold the participating cards exclusively in one process. Move these
    /// sessions into [crate::runtime::collective::ExchangeSession::join] on
    /// the opening thread before preparing any graph with exchange nodes.
    pub fn open_exchange(module: u8, config: DagConfig, exchange_bytes: u32) -> Result<Self> {
        let config = config.check_capacity(MAX_STOCK_SHARED_BYTES - SHARED)?;
        let size = lease_size(exchange_bytes)?;
        let shared = config.total_shared_bytes()?;
        if module >= 8 { return Err("exchange module outside 0..8".into()); }
        verify_prog_environment(None)?;
        crate::runtime::lease()?;
        let api = load_verified_api()?;
        let sysfs = discover_cards_sysfs()?.remove(&module).ok_or("exchange module absent")?;
        let ports = CardPortSnapshot::read(&sysfs.ib_name)?;
        let health = CardHealthSnapshot::read(sysfs.accel_index, module)?;
        verify_pre_open_operational(std::slice::from_ref(&health))?;
        check_not_stopped()?;
        let open = || -> Result<Self> {
            let mut dev = Device::initialize_on(api, Images::Stock, Some(module))?;
            // Reserve the contiguous lease before allocating large, possibly
            // fragmented data segments. Never truncate their base or length.
            let lease = dev.allocate(c"global_hbm", u64::from(size), PAGE)?;
            let allocation = Arena::hbm(lease.info.device_address, lease.bytes)?.backing();
            let table = dev.allocate(c"hbm_shared", SHARED, PAGE)?;
            let tables = Arena::hbm(table.info.device_address, table.bytes)?.backing();
            if table.info.core_address != tables.address() as u32 {
                return Err("exchange table core address mismatch".into());
            }
            let acquired = Session::acquire_dag_on(dev, Images::Stock, H6_BYTES,
                config.hbm_bytes, shared, None, None)?;
            let mut dag = Self::from_acquired(acquired, Images::Stock)?;
            if dag.session.mme.num_completions != 4 || dag.session.tpc.num_completions != 24 {
                return Err("unexpected exchange cluster completions".into());
            }
            dag.state.add_exchange_storage(allocation, tables, dag.session.shared_span()?)?;
            // The private prefix and command arena are visible to the internal
            // transfer path only. The binder sees just the application buffer.
            dag.session.hbm_segments.extend([allocation, tables]);
            dag.exchange = Some(ExchangeStorage {
                sysfs, ports, health: Some(health.clone()), allocation, tables,
            });
            Ok(dag)
        };
        open().map_err(|e| match check_closed(&[health]) {
            Ok(()) => e,
            Err(close) => format!("{e}. {close}").into(),
        })
    }

    /// Application part of this module's NIC lease. Usable as ordinary
    /// resident data before join and between drained group programs.
    pub fn exchange_buffer(&self) -> Result<ResidentBuffer> {
        self.state.check_healthy()?;
        let span = self.state.exchange_hbm.ok_or("session was opened without exchanges")?;
        Ok(ResidentBuffer { owner_id: self.state.owner_id, memory: Memory::Hbm, span })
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
        self.session.dev.hold();
    }

    pub(in crate::runtime) fn take_exchange_health(&mut self) -> Result<CardHealthSnapshot> {
        self.exchange.as_mut().and_then(|s| s.health.take()).ok_or_else(|| "missing health snapshot".into())
    }

    pub(in crate::runtime) fn exchange_binder(&self) -> Result<(DagBinder<'_>, &[Span])> {
        self.state.check_healthy()?;
        Ok((DagBinder { state: &self.state }, &self.state.data_buffers))
    }

    pub(in crate::runtime) fn compile_exchange(&self, graph: &ExchangeGraph<'_>, commands: Span, tiled: bool) -> Result<Dag> {
        let dag = self.state.compile_exchange(graph, commands, &self.sync.pool, tiled)?;
        self.session.preflight_graph(&dag)?;
        Ok(dag)
    }

    pub(in crate::runtime) fn exchange_upload(&mut self, span: Span, data: &[u8]) -> Result<()> {
        self.state.check_healthy()?;
        self.session.upload(span, data).inspect_err(|_| self.state.taint())
    }

    pub(in crate::runtime) fn exchange_download(&mut self, span: Span) -> Result<Vec<u8>> {
        self.state.check_healthy()?;
        self.session.download(span).inspect_err(|_| self.state.taint())
    }

    fn check_exchange_idle(&mut self) -> Result<()> {
        self.state.check_healthy()?;
        self.state.clear_carried_idle();
        self.unaudited = 0;
        if self.sync.all_counters() != [0;8] {
            return Err("compute counters not idle".into());
        }
        Ok(())
    }

    pub(in crate::runtime) fn exchange_ccb(&mut self, dag: &Dag) -> Result<Ccb> {
        self.check_exchange_idle()?;
        let ccb = self.session.dag_ccb(dag)?;
        self.sync.configure(&self.session.dev.api, dag.configuration())?;
        Ok(ccb)
    }

    pub(in crate::runtime) fn submit_exchange(&mut self, ccb: Ccb, increments: u32) -> Result<u64> {
        let q = &mut self.session.compute;
        let target = q.state.current_value.checked_add(u64::from(increments)).ok_or("CG wrap")?;
        q.publish(&self.session.dev, &ccb.finish()?)?;
        Ok(target)
    }

    pub(in crate::runtime) fn poll_exchange(&mut self, target: u64, timeout: Duration, drain: bool) -> Result<bool> {
        self.session.compute.poll_group(&self.session.dev,target,timeout,
            || if drain { Ok(()) } else { check_not_stopped() })
    }

    pub(in crate::runtime) fn verify_exchange(&self, target: u64, counters: [u32;2]) -> Result<()> {
        if self.session.compute.state.current_value != target {
            return Err("unexpected compute CG after exchange".into());
        }
        check_sobs(self.sync.all_counters(),counters)
    }

    pub(in crate::runtime) fn clear_exchange_compute(&self) -> Result<()> {
        self.sync.clear_pair(&self.session.dev.api)?;
        self.sync.configure(&self.session.dev.api, &self.state.monitor_config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        let tables = span(0x5100_0000,SHARED);
        let state = ResidentState::from_pools(span(0x7000_0000,H6_BYTES),
            &[span(2<<30,6<<30),span(12<<30,6<<30)], crate::arena::SRAM_BYTES, shared,&pool,false)?;
        Ok((state,pool,shared,tables))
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
            assert!(s.add_exchange_storage(bad,tables,shared).is_err());
        }
        assert!(s.add_exchange_storage(lease,span(0x5000_0000,SHARED),shared).is_err());
        s.add_exchange_storage(lease,tables,shared)?;
        let mut buffer = ResidentBuffer {owner_id:s.owner_id, memory:Memory::Hbm,
            span:s.exchange_hbm.unwrap()};
        assert_eq!(s.check_data_transfer(buffer,0,256)?.address(),lease.address()+PREFIX);
        assert!(s.check_data_transfer(buffer,buffer.bytes()-1,2).is_err());
        for private in [tables,lease,shared,s.h6_reserved] {
            buffer.span = private;
            assert!(s.check_data_transfer(buffer,0,256).is_err());
        }
        assert!(s.add_exchange_storage(lease,tables,shared).is_err());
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
                s.add_exchange_storage(allocation,tables,shared)?;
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
                let commands = tables.subspan(8<<20,1<<20)?;
                assert!(!ordinary.command_span().overlaps(commands));
                let dag = ExchangeGraph::check_limits(s.compile_exchange(&graph,commands,&pool,false)?)?;
                graph.buffers.push(m.dummy_tx);
                assert!(s.compile_exchange(&graph,commands,&pool,false).is_err());
                graph.buffers.pop();
                graph.kernels.push((commands,&kernel));
                assert!(s.compile_exchange(&graph,commands,&pool,false).is_err());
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
}
