// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checked stock compute DAGs. Node numbers are indices in the input slice.
//! A single CCB holds multiple fenced lists. No host wait occurs between them.

use super::*;
use crate::{
    arena::{Arena, Span},
    tpc::{Authenticated, Cache, Element, Launch},
};
use g2cf_mme_desc::{BLayout, CMD_COMMIT, Fp32Gemm, Gemm, Input};

#[cfg(test)]
mod tests;
mod validate;

const PAGE: usize = 4096;
const CONTEXT: usize = 3072;
const ECB: usize = 3328;
const RING: usize = 65536;

/// Work is always encoded from checked descriptors. No raw QMAN input.
pub enum Operation {
    Gemm(Gemm),
    Fp32(Fp32Gemm),
    Tpc(Launch),
}

pub struct Node {
    pub op: Operation,
    /// Distinct direct predecessors, in any order. Control edges are allowed.
    pub after: Vec<usize>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct KernelBinding {
    pub(crate) window: Span,
    pub(crate) digest: [u8; 48],
    pub(crate) needs_h6: bool,
}

impl KernelBinding {
    pub(crate) fn from_authenticated(window: Span, kernel: &Authenticated<'_>) -> Self {
        Self {
            window,
            digest: kernel.digest(),
            needs_h6: kernel.needs_h6(),
        }
    }
}

/// Resident pages and immutable monitor configuration for one publication.
/// Keep the data, code, command allocation and private SM pools exclusive
/// through the last CG increment.
pub struct Dag {
    storage: Span,
    image: Vec<u8>,
    jobs: Vec<Job>,
    configuration: Vec<(usize, u32)>,
    counters: [u32; 2],
    needs_h6: bool,
}

impl Dag {
    /// Data, command capacity and authenticated code windows must be separate
    /// live suballocations. Upload and verify all images before submission.
    ///
    /// Table-free offline constructor: rejects any H6-requiring TPC kernel.
    /// Mixed MME + H6-requiring TPC DAGs must be prepared through an owning
    /// live runtime session with a verified H6 installation.
    pub fn new(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        let bindings: Vec<_> = kernels
            .iter()
            .map(|&(w, k)| KernelBinding::from_authenticated(w, k))
            .collect();
        Self::build(nodes, buffers, commands, &bindings, pool, None)
    }

    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    pub(crate) fn new_with_h6(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[KernelBinding],
        pool: &SyncPool,
        h6: Option<(&h6::VerifiedH6, Span)>,
    ) -> Result<Self> {
        let verified_table = match h6 {
            Some((proof, table)) => {
                if !proof.matches(table) {
                    return Err(PacketError::Sync);
                }
                Some(table)
            }
            None => None,
        };
        Self::build(nodes, buffers, commands, kernels, pool, verified_table)
    }

    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    pub(crate) fn page_count(nodes: &[Node]) -> Result<usize> {
        if nodes.is_empty() {
            return Err(PacketError::Empty);
        }
        let mut pages = 0usize;
        for node in nodes {
            let add = match &node.op {
                Operation::Gemm(g) => g
                    .tile_count()
                    .checked_add(1)
                    .ok_or(PacketError::Length)? as usize,
                Operation::Fp32(g) => g
                    .tile_count()
                    .checked_add(1)
                    .ok_or(PacketError::Length)? as usize,
                Operation::Tpc(_) => usize::from(!node.after.is_empty()) + 2,
            };
            pages = pages.checked_add(add).ok_or(PacketError::Length)?;
        }
        Ok(pages)
    }

    fn build(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[KernelBinding],
        pool: &SyncPool,
        verified_h6_table: Option<Span>,
    ) -> Result<Self> {
        let (order, needs_h6) =
            validate::order(nodes, buffers, commands, kernels, verified_h6_table)?;
        let mut dag = Self::empty(commands, needs_h6);
        let mut signals = vec![(0, 0); nodes.len()];
        // The two fixed rows can watch either counter without changing
        // MSB_SID. Configure while idle. Only the owning CP writes MON_ARM.
        let config = pool.monitor_plan(0, 0, 1, Group::Mme, None)?;
        if pool
            .monitor_plan(1, 0, 1, Group::Mme, None)?
            .configuration()
            != config.configuration()
        {
            return Err(PacketError::Sync);
        }
        dag.configuration.extend_from_slice(config.configuration());
        for id in order {
            let node = &nodes[id];
            let mut gates = [Vec::new(), Vec::new()];
            for &dep in &node.after {
                let (sob, target) = signals[dep];
                let plan = pool.monitor_plan(sob, 0, target, Group::Mme, None)?;
                for (engine, gate) in gates.iter_mut().enumerate() {
                    gate.extend(pool.arm_message(&plan, engine));
                    gate.extend(qman_fence3());
                }
            }
            let group = dag.work(&node.op, gates)?;
            // A WD's static descriptor precedes the dynamic commit. Signal
            // from a subsequent B2B-fenced list on the SAME producer group.
            let sob = group as u32;
            let total = &mut dag.counters[sob as usize];
            *total = advance(*total, group)?;
            signals[id] = (sob, *total);
            dag.page(group, &pool.signal(sob)?, false, None)?;
        }
        Ok(dag)
    }

    fn empty(storage: Span, needs_h6: bool) -> Self {
        Self {
            storage,
            image: Vec::new(),
            jobs: Vec::new(),
            configuration: vec![],
            counters: [0; 2],
            needs_h6,
        }
    }

    /// True if any TPC node in this DAG uses an H6-requiring lookup kernel.
    pub fn needs_h6(&self) -> bool {
        self.needs_h6
    }

    /// Read back all of these SM word offsets after configuration. The
    /// static programs perform the arms and consume every credit.
    pub fn configuration(&self) -> &[(usize, u32)] {
        &self.configuration
    }

    /// Final short SOB values at pool offsets [MME, TPC], starting at zero.
    pub fn counters(&self) -> [u32; 2] {
        self.counters
    }

    pub fn increments(&self) -> u32 {
        self.jobs.len() as u32
    }

    pub fn image(&self) -> (Span, &[u8]) {
        (
            self.storage
                .subspan(0, self.image.len() as u64)
                .expect("checked pages"),
            &self.image,
        )
    }

    /// Pass a fresh builder at the current byte PI, live completion counts
    /// [MME, TPC] and CG depth. Reserve one fetch and one CG slot.
    pub fn enqueue(
        &self,
        mut ccb: Ccb,
        stream: u32,
        cg: Completion,
        counts: [u32; 2],
        depth: u32,
    ) -> Result<Ccb> {
        if !ccb.words.is_empty() || ccb.requires_drain {
            return Err(PacketError::Sync);
        }
        if cg.force_order_inc != 1 || counts != [4, 24] || self.increments() >= depth {
            return Err(PacketError::Completion);
        }
        for job in &self.jobs {
            ccb.compute_lists(stream, cg, std::slice::from_ref(job))?;
        }
        if (ccb.words.len() * 4).next_multiple_of(ccb.quantum as usize) > RING - 256 {
            return Err(PacketError::Length);
        }
        ccb.requires_drain = true;
        Ok(ccb)
    }

    fn work(&mut self, op: &Operation, mut gates: [Vec<u32>; 2]) -> Result<Group> {
        let tiles = match op {
            Operation::Gemm(g) => g.tile_count(),
            Operation::Fp32(g) => g.tile_count(),
            Operation::Tpc(t) => {
                let mut program = Vec::new();
                if !gates[0].is_empty() {
                    // Split the broadcast across the two CPs. Each has
                    // consumed ALL predecessor credits before releasing
                    // exactly its own half of the TPC group.
                    for (engine, gate) in gates.iter_mut().enumerate() {
                        for i in (engine as u32..Group::Tpc.engines()).step_by(2) {
                            gate.extend(sync::message(sync::fence_address(Group::Tpc, i), 1));
                        }
                    }
                    self.page(Group::Mme, &gates.concat(), true, None)?;
                    program.extend(qman_fence3());
                }
                program.extend(t.program());
                self.page(Group::Tpc, &program, false, Some(t.context()))?;
                return Ok(Group::Tpc);
            }
        };
        for tile in 0..tiles {
            let mut programs = Vec::new();
            for (engine, gate) in gates.iter().enumerate() {
                if tile == 0 {
                    programs.extend_from_slice(gate);
                }
                let desc = match op {
                    Operation::Gemm(g) => g.descriptor(tile, engine as u32, 0),
                    Operation::Fp32(g) => g.descriptor(tile, engine as u32, 0),
                    Operation::Tpc(_) => unreachable!(),
                }
                .map_err(|_| PacketError::Job)?;
                programs.extend(mme_program(desc.words())?);
            }
            self.page(Group::Mme, &programs, true, Some(&mme_context(CMD_COMMIT)))?;
        }
        Ok(Group::Mme)
    }

    fn page(
        &mut self,
        group: Group,
        words: &[u32],
        paired: bool,
        context: Option<&[u32]>,
    ) -> Result<()> {
        let offset = self.image.len();
        let span = self
            .storage
            .subspan(offset as u64, PAGE as u64)
            .map_err(|_| PacketError::Length)?;
        if std::mem::size_of_val(words) > CONTEXT {
            return Err(PacketError::Length);
        }
        let base = span.address();
        let bytes = std::mem::size_of_val(words) as u32 / if paired { 2 } else { 1 };
        let job = Job {
            group,
            program: base,
            program_bytes: bytes,
            per_engine: paired,
            context: context.map(|_| base + CONTEXT as u64),
            ecb: (base + ECB as u64) as u32,
            completions: group.expected_completions(),
        };
        job.validate()?;
        let lists = engine::lists(bytes, context.map(|_| group), paired)?;
        self.image.resize(offset + PAGE, 0);
        let page = &mut self.image[offset..];
        chain::write_words(&mut page[..CONTEXT], words)?;
        chain::write_words(&mut page[CONTEXT..ECB], context.unwrap_or_default())?;
        chain::write_words(&mut page[ECB..], &lists)?;
        self.jobs.push(job);
        Ok(())
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn serial(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
    ) -> Result<(Span, Vec<u8>, Vec<Job>)> {
        let bindings: Vec<_> = kernels
            .iter()
            .map(|&(w, k)| KernelBinding::from_authenticated(w, k))
            .collect();
        let (order, needs_h6) = validate::order(nodes, buffers, commands, &bindings, None)?;
        let mut plan = Self::empty(commands, needs_h6);
        for id in order {
            plan.work(&nodes[id].op, [vec![], vec![]])?;
        }
        Ok((plan.image().0, plan.image, plan.jobs))
    }
}

fn advance(total: u32, group: Group) -> Result<u32> {
    total
        .checked_add(group.engines())
        .filter(|&n| n <= 0x7fff)
        .ok_or(PacketError::Sync)
}
