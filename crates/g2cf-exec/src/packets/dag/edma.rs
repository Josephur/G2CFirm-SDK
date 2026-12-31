// SPDX-License-Identifier: MIT OR Apache-2.0
//! Stock compute eDMA. The dynamic ECB hands off to one private static
//! program per compute rank. Never select or program a networking ARC.
use super::*;
use validate::ScheduleStep;

pub(super) const RANKS: usize = 5;
const LINE: u32 = 128;
pub(super) const SOB: u32 = Group::Edma as u32;
pub(super) const SOB_SECONDARY: u32 = SOB + 1;
pub(super) const FIRST_MON: u32 = 2;
const LIN_BYTES: usize = 24;
pub(super) const LIST_BYTES: usize = (RANKS + 1) * 256;

/// Byte-preserving linear or row-pitched copy. The element type describes
/// both endpoints for DAG edge validation. No format conversion takes place.
/// Pitches, width and length are bytes. Only complete 128-byte lines.
#[derive(Clone, Copy, Debug)]
pub struct EdmaTransfer {
    src: Span,
    dst: Span,
    rows: u32,
    width: u32,
    pitches: [u32; 2],
    kind: Element,
}

impl EdmaTransfer {
    pub fn linear(src: Span, dst: Span, bytes: u32, kind: Element) -> Result<Self> {
        Self::pitched(src, dst, 1, bytes, [bytes; 2], kind)
    }

    /// The last row may end at the exact allocation limit. Leading,
    /// trailing and intermediate padding is never transferred. Limit a
    /// strided transfer to 256 rows per rank and one static descriptor.
    pub fn pitched(
        src: Span,
        dst: Span,
        rows: u32,
        width: u32,
        pitches: [u32; 2],
        kind: Element,
    ) -> Result<Self> {
        if rows == 0 || width == 0 || !width.is_multiple_of(LINE) {
            return Err(PacketError::Length);
        }
        let view = |span: Span, pitch: u32| {
            if !span.address().is_multiple_of(LINE.into())
                || pitch < width
                || !pitch.is_multiple_of(LINE)
            {
                return Err(PacketError::Alignment);
            }
            let extent = u64::from(rows - 1) * u64::from(pitch) + u64::from(width);
            let len = u32::try_from(extent).map_err(|_| PacketError::Length)?;
            if !device_span(span.address(), len) {
                return Err(PacketError::Address);
            }
            span.subspan(0, extent).map_err(|_| PacketError::Address)
        };
        let src = view(src, pitches[0])?;
        let dst = view(dst, pitches[1])?;
        if src.overlaps(dst) {
            return Err(PacketError::Address);
        }
        if pitches == [width; 2] || rows == 1 {
            let bytes = width.checked_mul(rows).ok_or(PacketError::Length)?;
            return Ok(Self {
                src,
                dst,
                rows: 1,
                width: bytes,
                pitches: [bytes; 2],
                kind,
            });
        }
        if rows > RANKS as u32 * 256 {
            return Err(PacketError::Length);
        }
        Ok(Self {
            src,
            dst,
            rows,
            width,
            pitches,
            kind,
        })
    }

    pub fn element(&self) -> Element {
        self.kind
    }

    pub fn bytes(&self) -> u64 {
        u64::from(self.rows) * u64::from(self.width)
    }

    pub(crate) fn views(&self) -> [(Span, u32, u32, u32); 2] {
        let size = self.kind.bytes() as u32;
        [0, 1].map(|i| {
            (
                [self.src, self.dst][i],
                self.rows,
                self.width / size,
                self.pitches[i] / size,
            )
        })
    }

    pub(crate) fn packets(&self) -> usize {
        (self.rows as usize).div_ceil(RANKS)
    }

    // A linear transfer is divided into consecutive balanced stripes.
    // Strided rows are round-robin. A missing row becomes three 8-byte
    // QMAN NOPs, keeping every rank's static descriptor the same size.
    pub(crate) fn slice(&self, rank: usize, i: usize) -> Option<(u64, u64, u32)> {
        if self.rows == 1 {
            let lines = self.width / LINE;
            let q = lines / RANKS as u32;
            let rem = lines % RANKS as u32;
            let r = rank as u32;
            let off = u64::from((q * r + r.min(rem)) * LINE);
            let len = (q + u32::from(r < rem)) * LINE;
            (len > 0).then_some((self.src.address() + off, self.dst.address() + off, len))
        } else {
            let row = (i * RANKS + rank) as u64;
            (row < u64::from(self.rows)).then(|| {
                (
                    self.src.address() + row * u64::from(self.pitches[0]),
                    self.dst.address() + row * u64::from(self.pitches[1]),
                    self.width,
                )
            })
        }
    }

    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    fn program_bytes(&self, deps: usize) -> Result<u32> {
        Self::list_bytes(self.packets(), deps)
    }

    fn list_bytes(packets: usize, deps: usize) -> Result<u32> {
        let bytes = packets
            .checked_add(deps)
            .and_then(|n| n.checked_mul(LIN_BYTES))
            .and_then(|n| n.checked_add(16))
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(PacketError::Length)?;
        engine::check_program_length(bytes)?;
        Ok(bytes)
    }

    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    pub(super) fn pages(&self, deps: usize) -> Result<usize> {
        let n = self.program_bytes(deps)? as usize;
        Ok(((n * RANKS).next_multiple_of(256) + LIST_BYTES).div_ceil(PAGE))
    }

    pub(super) fn dynamic_pages(&self, deps: usize) -> Result<usize> {
        // Worst-case CORE_CTX dynamic eDMA program per rank:
        // deps * 24 B + 112 B one-time CTRL/zero init + packets * 56 B + 16 B signal.
        let bytes = deps
            .checked_mul(LIN_BYTES)
            .and_then(|n| n.checked_add(112))
            .and_then(|n| n.checked_add(self.packets().checked_mul(56)?))
            .and_then(|n| n.checked_add(16))
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(PacketError::Length)?;
        engine::check_program_length(bytes)?;
        Ok(((bytes as usize * RANKS).next_multiple_of(256) + LIST_BYTES).div_ceil(PAGE))
    }

    pub(super) fn touches_dynamic(&self, bases: &dynamic_bases::DynamicBaseLayout) -> Result<bool> {
        Ok(bases.resolve_span(self.src)?.is_some() || bases.resolve_span(self.dst)?.is_some())
    }
}

/// Emit one-time eDMA `CORE_CTX` zero initialization (`CTRL = 0`,
/// `SRC_TSIZE_0..DST_OFFSET_HI = 0`) so 1D linear `CTX_COMMIT` (`LIN = 1`)
/// inherits no stale strides, offsets, or write-completion state.
/// Tier B: `dcore0_edma0_core_ctx_regs.h`, `gaudi2_security.c`.
pub(super) fn push_edma_core_ctx_init(program: &mut Vec<u32>) -> Result<()> {
    let ctrl = g2cf_proto::qman::encode_wreg32(
        g2cf_proto::qman::EDMA_CORE_CTX_CTRL,
        0,
        false,
        false,
        true,
    )
    .map_err(|_| PacketError::Address)?;
    program.extend_from_slice(&ctrl);
    // 12 qwords (`0xb878..=0xb8d4`): SRC_TSIZE_0..4, SRC_STRIDE_1..4,
    // DST_TSIZE_1..4, DST_STRIDE_1..4, WR_COMP_*, SRC/DST_OFFSET_LO/HI.
    let zero_hdr = g2cf_proto::qman::encode_wreg_bulk_header(
        g2cf_proto::qman::EDMA_CORE_CTX_SRC_TSIZE_0,
        12,
        false,
        false,
        true,
    )
    .map_err(|_| PacketError::Address)?;
    program.extend_from_slice(&zero_hdr);
    program.resize(program.len() + 24, 0);
    Ok(())
}

/// Emit one 1D linear eDMA `CORE_CTX` transfer using `PACKET_WREG_64_SHORT` /
/// `PACKET_WREG_64_LONG` for any dynamic endpoint and `PACKET_WREG_BULK` for
/// any static endpoint, ending with `WREG_32(CORE_CTX_COMMIT, LIN)`.
/// Tier B: `dcore0_edma0_core_ctx_regs.h`, `dma_core_ctx_regs.h`,
/// `synapse/src/platform/gaudi2/graph_compiler/command_queue.cpp:355-380`.
pub(super) fn push_edma_core_ctx_copy(
    program: &mut Vec<u32>,
    src: u64,
    dst: u64,
    bytes: u32,
    bases: &dynamic_bases::DynamicBaseLayout,
) -> Result<()> {
    let src_sz = g2cf_proto::qman::encode_wreg32(
        g2cf_proto::qman::EDMA_CORE_CTX_SRC_TSIZE_0,
        bytes,
        false,
        false,
        true,
    )
    .map_err(|_| PacketError::Address)?;
    program.extend_from_slice(&src_sz);
    dynamic_bases::push_addr64(
        program,
        g2cf_proto::qman::EDMA_CORE_CTX_SRC_BASE_LO,
        src,
        Some(bases),
        false,
    )?;
    dynamic_bases::push_addr64(
        program,
        g2cf_proto::qman::EDMA_CORE_CTX_DST_BASE_LO,
        dst,
        Some(bases),
        false,
    )?;
    let dst_sz = g2cf_proto::qman::encode_wreg32(
        g2cf_proto::qman::EDMA_CORE_CTX_DST_TSIZE_0,
        bytes,
        false,
        false,
        true,
    )
    .map_err(|_| PacketError::Address)?;
    program.extend_from_slice(&dst_sz);
    let commit = g2cf_proto::qman::encode_wreg32(
        g2cf_proto::qman::EDMA_CORE_CTX_COMMIT,
        g2cf_proto::qman::EDMA_COMMIT_LIN,
        false,
        false,
        true,
    )
    .map_err(|_| PacketError::Address)?;
    program.extend_from_slice(&commit);
    Ok(())
}

/// Pad all five rank programs to the same even dword length with `qman_nop()`.
pub(super) fn equalize_rank_programs(programs: &mut [Vec<u32>; RANKS]) -> Result<()> {
    let max_words = programs.iter().map(Vec::len).max().unwrap_or(0);
    if !max_words.is_multiple_of(2) {
        return Err(PacketError::Length);
    }
    for program in programs.iter_mut() {
        if !program.len().is_multiple_of(2) {
            return Err(PacketError::Length);
        }
        while program.len() < max_words {
            program.extend(qman_nop());
        }
    }
    Ok(())
}

impl Dag {
    pub(super) fn configure_edma(&mut self, pool: &SyncPool) -> Result<()> {
        // All three short counters must share the full monitor configuration.
        let first = pool.monitor_plan(SOB, FIRST_MON, 1, Group::Edma, None)?;
        for sob in 0..=SOB {
            if pool
                .monitor_plan(sob, FIRST_MON, 1, Group::Edma, None)?
                .configuration()
                != first.configuration()
                || pool
                    .monitor_plan(sob, 0, 1, Group::Mme, None)?
                    .configuration()
                    != self.configuration
            {
                return Err(PacketError::Sync);
            }
        }
        self.configuration.extend_from_slice(first.configuration());
        Ok(())
    }

    /// Verify that the secondary per-bank eDMA SOB (pool offset 3) shares the
    /// exact monitor configuration (`MSB_SID`) with the already-validated
    /// MME (rows 0..1) and eDMA (rows 2..6) monitor plans.
    pub(super) fn verify_edma_secondary_sob(&self, pool: &SyncPool) -> Result<()> {
        let mme = pool.monitor_plan(0, 0, 1, Group::Mme, None)?;
        let edma = pool.monitor_plan(SOB, FIRST_MON, 1, Group::Edma, None)?;
        if pool
            .monitor_plan(SOB_SECONDARY, 0, 1, Group::Mme, None)?
            .configuration()
            != mme.configuration()
            || pool
                .monitor_plan(SOB_SECONDARY, FIRST_MON, 1, Group::Edma, None)?
                .configuration()
                != edma.configuration()
        {
            return Err(PacketError::Sync);
        }
        Ok(())
    }

    fn stage_edma(
        &mut self,
        t: EdmaTransfer,
        pool: &SyncPool,
        deps: &[usize],
        signals: &Signals,
    ) -> Result<Job> {
        self.stage_edma_list(&[t], pool, deps, signals)
    }

    fn stage_edma_list(
        &mut self,
        copies: &[EdmaTransfer],
        pool: &SyncPool,
        deps: &[usize],
        signals: &Signals,
    ) -> Result<Job> {
        let packets = copies.iter().try_fold(0usize, |count, t| {
            count.checked_add(t.packets()).ok_or(PacketError::Length)
        })?;
        if packets == 0 {
            return Err(PacketError::Empty);
        }
        let any_dynamic = match self.compile_bases.as_ref() {
            Some(bases) => {
                let mut hit = false;
                for t in copies {
                    if t.touches_dynamic(bases)? {
                        hit = true;
                    }
                }
                hit
            }
            None => false,
        };
        let mut programs: [Vec<u32>; RANKS] = std::array::from_fn(|_| Vec::new());
        for &dep in deps {
            let (sob, target) = signals.targets[dep];
            let monitor = pool.monitor_plan(sob, FIRST_MON, target, Group::Edma, None)?;
            for (rank, program) in programs.iter_mut().enumerate() {
                program.extend(pool.arm_message(&monitor, rank));
                program.extend(qman_fence3());
            }
        }
        if any_dynamic {
            let bases = self.compile_bases.as_ref().ok_or(PacketError::Job)?;
            for (rank, program) in programs.iter_mut().enumerate() {
                push_edma_core_ctx_init(program)?;
                for t in copies {
                    for i in 0..t.packets() {
                        if let Some((src, dst, bytes)) = t.slice(rank, i) {
                            push_edma_core_ctx_copy(program, src, dst, bytes, bases)?;
                        }
                    }
                }
            }
            equalize_rank_programs(&mut programs)?;
            for program in programs.iter_mut() {
                program.extend(pool.signal(SOB)?);
            }
            let n = u32::try_from(programs[0].len().checked_mul(4).ok_or(PacketError::Length)?)
                .map_err(|_| PacketError::Length)?;
            engine::check_program_length(n)?;
            self.dynamic_active_groups |= dynamic_bases::GROUP_BIT_EDMA;
            self.stage_edma_programs(n, &programs)
        } else {
            let n = EdmaTransfer::list_bytes(packets, deps.len())?;
            for (rank, program) in programs.iter_mut().enumerate() {
                for t in copies {
                    for i in 0..t.packets() {
                        if let Some((src, dst, bytes)) = t.slice(rank, i) {
                            // Tier B gaudi2_packets.h packet_lin_dma. MB, opcode 9,
                            // no register-based WRCOMP or format conversion. EB on
                            // the following message waits for all earlier copies.
                            program.extend([
                                bytes,
                                0x8900_0000,
                                src as u32,
                                (src >> 32) as u32,
                                dst as u32,
                                (dst >> 32) as u32,
                            ]);
                        } else {
                            for _ in 0..3 {
                                program.extend(qman_nop());
                            }
                        }
                    }
                }
                program.extend(pool.signal(SOB)?);
            }
            self.stage_edma_programs(n, &programs)
        }
    }

    pub(super) fn stage_edma_programs(&mut self, n: u32, programs: &[Vec<u32>; RANKS]) -> Result<Job> {
        let size = ((n as usize * RANKS).next_multiple_of(256) + LIST_BYTES).next_multiple_of(PAGE);
        let off = self.image.len();
        let span = self
            .storage
            .subspan(off as u64, size as u64)
            .map_err(|_| PacketError::CommandSpace)?;
        let ecb = (n as usize * RANKS).next_multiple_of(256);
        let job = Job {
            group: Group::Edma,
            program: span.address(),
            program_bytes: n,
            context: None,
            ecb: (span.address() + ecb as u64) as u32,
            per_engine: true,
            completions: Group::Edma.expected_completions(),
        };
        job.validate()?;
        self.image.resize(off + size, 0);
        for (rank, program) in programs.iter().enumerate() {
            if program.len() * 4 != n as usize {
                return Err(PacketError::Length);
            }
            let start = off + rank * n as usize;
            chain::write_words(&mut self.image[start..start + n as usize], program)?;
        }
        let lists = engine::ranked_lists(n, None, RANKS)?;
        chain::write_words(&mut self.image[off + ecb..off + size], &lists)?;
        Ok(job)
    }

    // All copies have no incoming or outgoing edges. The caller has run
    // full validation, so read aliases are immutable and all destinations
    // are disjoint from compute and from every other copy. One final EB
    // signals completion of the entire list on each of the five ranks.
    pub(super) fn attach_prefetch(
        &mut self,
        order: &[ScheduleStep],
        copies: &[EdmaTransfer],
        pool: &SyncPool,
        signals: &Signals,
    ) -> Result<()> {
        let [dispatch] = self.dispatches.as_slice() else {
            return Err(PacketError::Job);
        };
        let work = *dispatch;
        if self.counters != [0; 2] || self.edma_counter != 0 || self.compact.is_some() {
            return Err(PacketError::Sync);
        }
        let copy = (self.stage_edma_list(copies, pool, &[], signals)?, 1, 1);
        self.dispatches[0] = match work {
            Dispatch::Pipeline([m, t]) => Dispatch::Three([m, t, copy]),
            Dispatch::Single(j, d, s) if j.context.is_some() => {
                Dispatch::Independent([(j, d, s), copy])
            }
            _ => return Err(PacketError::Job),
        };
        self.edma_counter = advance(0, Group::Edma)?;
        self.linear = dispatch_map::LinearGroups::default();
        self.linear.push(planning::ids(order));
        Ok(())
    }

    // Take only adjacent ready steps without moving past any producer.
    // A TPC relay is staged before the shared barrier. Each MME / TPC
    // producer retains its own fenced post-work signal. eDMA signals inline.
    pub(super) fn copy_group(
        &mut self,
        nodes: &[Node],
        schedule: &[ScheduleStep],
        pool: &SyncPool,
        signals: &mut Signals,
        independent: bool,
    ) -> Result<usize> {
        // Keep a validated route writer and its train inseparable. The
        // writer uses its original virtual-SOB edge and both groups keep
        // their normal post-work signals. Only the third list is independent.
        if independent {
            match schedule {
                [
                    ScheduleStep::FusedTpcCompact { tpc, compact },
                    ScheduleStep::Single(id),
                    ..,
                ]
                | [
                    ScheduleStep::Single(id),
                    ScheduleStep::FusedTpcCompact { tpc, compact },
                    ..,
                ] => {
                    if let Operation::Edma(copy) = nodes[*id].op {
                        let dependent = nodes[*id].after.iter().any(|i| i == tpc || i == compact)
                            || nodes[*tpc].after.contains(id)
                            || nodes[*compact].after.contains(id);
                        if !dependent {
                            let [t, m] = self.publication(nodes, *tpc, *compact, pool, signals)?;
                            let e = self.stage_edma(copy, pool, &nodes[*id].after, signals)?;
                            self.linear.push(planning::ids(&schedule[..2]));
                            self.dispatches.push(Dispatch::Three([t, m, (e, 1, 1)]));
                            self.edma_counter = advance(self.edma_counter, Group::Edma)?;
                            signals.targets[*id] = (SOB, self.edma_counter);
                            self.route_signals(pool, signals, *compact, Some(*tpc), None)?;
                            return Ok(2);
                        }
                    }
                }
                _ => {}
            }
        }
        let mut ids = Vec::with_capacity(3);
        let mut groups = Vec::with_capacity(3);
        for &step in schedule.iter().take(if independent { 3 } else { 1 }) {
            let ScheduleStep::Single(id) = step else {
                break;
            };
            let node = &nodes[id];
            let group = match &node.op {
                Operation::Edma(_) => Group::Edma,
                Operation::Tpc(_) => Group::Tpc,
                Operation::CompactMme(_) | Operation::Reduction(_) => Group::Mme,
                Operation::ExternalSignal(_) | Operation::ExternalWait(_) => break,
                op if validate::stock_counts(op).1 == 1 => Group::Mme,
                _ => break,
            };
            if groups.contains(&group) || node.after.iter().any(|d| ids.contains(d)) {
                break;
            }
            groups.push(group);
            ids.push(id);
        }
        if !groups.contains(&Group::Edma) {
            return Ok(0);
        }
        let mut jobs = Vec::with_capacity(ids.len());
        for (&id, &group) in ids.iter().zip(&groups) {
            let node = &nodes[id];
            let job = if let Operation::Edma(t) = node.op {
                (self.stage_edma(t, pool, &node.after, signals)?, 1, 1)
            } else {
                let gates = signals.gates(pool, group, &node.after, None)?;
                match &node.op {
                    Operation::Tpc(t) => {
                        let prefix = self.tpc_prefix(gates)?;
                        (self.stage_tpc_run(&[t], prefix)?, 1, 1)
                    }
                    Operation::CompactMme(t) => self.stage_train(t, &gates, false)?,
                    Operation::Reduction(r) => self.stage_reduction(*r, &gates)?,
                    op => (self.stage_tile(op, 0, &gates)?, 1, 1),
                }
            };
            jobs.push(job);
        }
        self.linear.push(ids.iter().copied());
        self.dispatches.push(match *jobs.as_slice() {
            [(job, d, s)] => Dispatch::Single(job, d, s),
            [a, b] => Dispatch::Independent([a, b]),
            [a, b, c] => Dispatch::Three([a, b, c]),
            _ => return Err(PacketError::Job),
        });
        for (&id, &group) in ids.iter().zip(&groups) {
            if group == Group::Edma {
                self.edma_counter = advance(self.edma_counter, group)?;
                signals.targets[id] = (SOB, self.edma_counter);
            } else {
                self.emit_signal(pool, group, id, &mut signals.targets)?;
            }
        }
        Ok(ids.len())
    }
}
