// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent batches and complete chains embedded in a validated schedule.
use super::*;

pub(super) struct Grouped<'a> {
    pub nodes: &'a [Node],
    pub consumers: Vec<usize>,
    pub allow_branches: bool,
    pub fusion: Option<(Fusion, &'a [Span])>,
}

pub(super) struct Candidate<'a> {
    pub branch: Option<Branch>,
    pub first: usize,
    pub last: usize,
    pub a: &'a Gemm,
    pub tpc: &'a Launch,
    pub b: &'a Gemm,
}

impl<'a> Grouped<'a> {
    // Look only at consecutive single-node steps in the validated order.
    // Only the planner can extend a triple to a checked join or fork.
    // Other policies still require private internal edges.
    pub(super) fn candidate(
        &self,
        schedule: &[validate::ScheduleStep],
        commands: Span,
    ) -> Option<Candidate<'a>> {
        use validate::ScheduleStep::Single;
        let &[Single(first), Single(mid), Single(last), ..] = schedule else {
            return None;
        };
        if let Ok(plain) = self.check_chain(first, mid, last, commands) {
            return Some(plain);
        }
        if !self.allow_branches {
            return None;
        }
        // Preserve an already chosen ordinary triple starting at last.
        if matches!(&schedule[3..], [Single(next), Single(end), ..]
            if self.check_chain(last, *next, *end, commands).is_ok())
        {
            return None;
        }
        self.branch_candidate(first, mid, last, commands)
    }

    pub(super) fn check_chain(
        &self,
        first: usize,
        mid: usize,
        last: usize,
        commands: Span,
    ) -> std::result::Result<Candidate<'a>, ChainBlock> {
        let (_, buffers) = self.fusion.ok_or(ChainBlock::Views)?;
        let [x, y, z] = [first, mid, last].map(|i| &self.nodes[i]);
        let Operation::Gemm(a) = &x.op else {
            return Err(ChainBlock::Product(first));
        };
        let Operation::Tpc(tpc) = &y.op else {
            return Err(ChainBlock::Views);
        };
        let Operation::Gemm(b) = &z.op else {
            return Err(ChainBlock::Product(last));
        };
        if x.after.len() > MmeTpcMme::MAX_GATES {
            return Err(ChainBlock::Gates(x.after.len()));
        }
        if y.after != [first] {
            return Err(ChainBlock::Inputs(y.after.len()));
        }
        if z.after != [mid] {
            return Err(ChainBlock::Join(last));
        }
        for node in [first, mid] {
            let count = self.consumers[node];
            if count != 1 {
                return Err(ChainBlock::Consumers { node, count });
            }
        }
        // A partial matrix edge can be valid for a general DAG. Only
        // this stricter shape test falls back. Encoding errors propagate.
        chain::validate_links(buffers, commands, a, tpc, b).map_err(|_| ChainBlock::Views)?;
        Ok(Candidate {
            branch: None,
            first,
            last,
            a,
            tpc,
            b,
        })
    }
}

impl Dag {
    /// Like [`Self::new_grouped`], automatically fusing eligible adjacent
    /// MME → TPC → MME triples in the validated topological order. The
    /// caller must verify the stock compute SO and reset monitor pools.
    /// Each barrier allocates and releases its own set, as in a grouped DAG.
    pub fn new_fused(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        Self::stock(
            nodes,
            buffers,
            commands,
            kernels,
            pool,
            Signaling::Fused {
                table: None,
                depth: 0,
                policy: Fusion::Chains,
            },
        )
    }

    /// Number of MME → TPC → MME triples sharing a hardware barrier.
    /// Excludes Compact publications and paired static relays.
    pub fn fused_chains(&self) -> usize {
        self.dispatches
            .iter()
            .filter(|d| {
                matches!(d, Dispatch::Fused([(a, ..), (b, ..)])
                if a.group == Group::Mme && b.group == Group::Tpc
                    && a.context.is_some() && b.context.is_some())
            })
            .count()
    }

    /// Tier B HCL gaudi2_arc_host_packets.h, SO_SET_COUNT. Budget a full
    /// set per chain without relying on mid-publication recycling.
    pub const MAX_CHAINS: usize = 16;

    /// Offline, table-free stock plan for independent MME → TPC → MME
    /// triples. Each triple starting at `i` has edges `[]`, `[i]`, `[i+1]`.
    /// Supply the configured compute SO set count, distinct from CG depth.
    /// As for [`Self::new`], the caller owns the mapping and must upload
    /// and verify all images before submitting. The resident runtime's
    /// `DagSession::prepare_chains` performs these checks on the live owner.
    pub fn new_chains(
        nodes: &[Node],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
        so_sets: usize,
    ) -> Result<Self> {
        if so_sets > Self::MAX_CHAINS || Self::chain_pages(nodes)? / 2 > so_sets {
            return Err(PacketError::Sync);
        }
        Self::stock(nodes, buffers, commands, kernels, pool, Signaling::Chains)
    }

    pub(crate) fn chain_pages(nodes: &[Node]) -> Result<usize> {
        if nodes.is_empty() {
            return Err(PacketError::Empty);
        }
        if !nodes.len().is_multiple_of(3) || nodes.len() / 3 > Self::MAX_CHAINS {
            return Err(PacketError::Length);
        }
        for (i, triple) in nodes.chunks_exact(3).enumerate() {
            if !triple[0].after.is_empty()
                || triple[1].after != [3 * i]
                || triple[2].after != [3 * i + 1]
            {
                return Err(PacketError::Job);
            }
        }
        Ok(2 * (nodes.len() / 3))
    }

    // validate::order has proved ownership, access independence, staged
    // kernel identity, cache order and any H6 requirement across the group.
    // The stricter chain contract requires two complete matrix edges.
    pub(super) fn independent_chains(&mut self, nodes: &[Node], buffers: &[Span]) -> Result<()> {
        Self::chain_pages(nodes)?;
        for triple in nodes.chunks_exact(3) {
            let (Operation::Gemm(first), Operation::Tpc(tpc), Operation::Gemm(last)) =
                (&triple[0].op, &triple[1].op, &triple[2].op)
            else {
                return Err(PacketError::Job);
            };
            chain::validate_links(buffers, self.storage, first, tpc, last)?;
            self.stage_chain(first, tpc, last, &[vec![], vec![]], false)?;
        }
        Ok(())
    }

    pub(super) fn stage_chain(
        &mut self,
        first: &Gemm,
        tpc: &Launch,
        last: &Gemm,
        gates: &[Vec<u32>; 2],
        combined: bool,
    ) -> Result<()> {
        let commands = self
            .storage
            .subspan(self.image.len() as u64, MmeTpcMme::COMMAND_BYTES)
            .map_err(|_| PacketError::CommandSpace)?;
        let (chain, active) = MmeTpcMme::encode_with_bases(
            commands,
            first,
            tpc,
            last,
            gates,
            combined,
            self.compile_bases.as_ref(),
        )?;
        self.dynamic_active_groups |= active;
        self.image.extend_from_slice(chain.image().1);
        self.dispatches
            .push(Dispatch::Fused(chain.jobs.map(|job| (job, 1, 1))));
        self.issued_mme_wds = self
            .issued_mme_wds
            .checked_add(2)
            .ok_or(PacketError::Length)?;
        Ok(())
    }
}
