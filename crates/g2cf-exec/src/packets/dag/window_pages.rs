// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline page count for stock tiled windows. It runs the encoder of the
//! owning session on a stand-in command address and keeps only the size.
use super::*;
use g2cf_proto::mme_indirect::G2CF_HBM_VA_PREFIX_VAL;

/// Largest command image, one complete core region.
const REGION: u64 = 0x1000_0000;
/// Any sync manager. The commands have the same length for each of them.
const SYNC_MANAGER: u64 = 0x1000_007f_fc50_0000;

impl Dag {
    /// Exact number of 4 KiB command pages that
    /// [`DagSession::prepare_tiled_windows`] or
    /// [`DagSession::prepare_tiled_windows_reusing`] keeps for `nodes`. Opens
    /// no device and reads no memory. The nodes pass through the encoder that
    /// the session uses, so any edge or operation it refuses is an error here
    /// too, and the time is that of one offline encoding.
    ///
    /// Pass the same `reuse` spans as for the preparation, or `&[]`. `depth`
    /// is the compute completion depth, 128 in the stock SCAL configuration.
    /// An open session reports it as [`DagSession::completion_depth`].
    ///
    /// **Addresses.** The count is exact for the addresses in `nodes`. Lists
    /// only write the registers that change between descriptors, so other
    /// buffer or kernel addresses can move a list across a page boundary.
    /// With placeholder [Arena] spans the count is an estimate, not a bound.
    /// Keep the sizes, order and alignment of the real allocations to stay
    /// close. The address of the command pages does not matter.
    ///
    /// **Arena size.** Preparation needs one contiguous free run of this many
    /// pages and no temporary pages beyond it. Programs prepared into a fresh
    /// arena without releases in between leave no gaps, so their counts add
    /// up. Put the sum in a [`CommandFootprint`] with one kernel window per
    /// distinct kernel: its `shared_bytes()` adds the alignment.
    ///
    /// **Not checked.** The count takes every operand span as owned. It does
    /// not know the session's buffers, staged kernels or command ring. eDMA
    /// and Compact nodes are refused, because this policy never takes them. A
    /// kernel that needs H6 is refused as well, since only an owning session
    /// can bind it. Use [Self::command_pages_upper_bound] for those programs.
    ///
    /// ```
    /// use g2cf_exec::{arena::Arena, packets::dag::{Dag, Node, Operation}};
    /// use g2cf_mme_desc::{Gemm, Input};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// // Placeholder addresses. No allocation exists yet.
    /// let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 64 << 20)?;
    /// let a = hbm.persistent(64 * 1024 * 2, 128)?;
    /// let b = hbm.persistent(1024 * 4096 * 2, 128)?;
    /// let mut nodes = vec![];
    /// for _ in 0..16 {
    ///     let c = hbm.persistent(64 * 4096 * 2, 128)?;
    ///     let product = Gemm::contiguous(
    ///         64, 1024, 4096, Input::Bf16, a.address(), b.address(), c.address(),
    ///     )?;
    ///     nodes.push(Node { op: Operation::Gemm(product), after: vec![] });
    /// }
    /// let pages = Dag::tiled_window_pages(&nodes, &[], 128)?;
    /// assert!(8 * pages < Dag::command_pages_upper_bound(&nodes)?);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// [`CommandFootprint`]: crate::runtime::dag::CommandFootprint
    /// [`DagSession::completion_depth`]: crate::runtime::dag::DagSession::completion_depth
    /// [`DagSession::prepare_tiled_windows`]: crate::runtime::dag::DagSession::prepare_tiled_windows
    /// [`DagSession::prepare_tiled_windows_reusing`]: crate::runtime::dag::DagSession::prepare_tiled_windows_reusing
    pub fn tiled_window_pages(nodes: &[Node], reuse: &[Span], depth: u32) -> Result<usize> {
        let bound = Self::command_pages_upper_bound(nodes)?;
        let buffers = operand_extents(nodes, reuse)?;
        let mut kernels: Vec<KernelBinding> = vec![];
        for node in nodes {
            if let Operation::Tpc(t) = &node.op {
                let seen = |k: &KernelBinding| k.window == t.code && k.digest == t.digest;
                if !kernels.iter().any(seen) {
                    kernels.push(KernelBinding {
                        window: t.code,
                        digest: t.digest,
                        needs_h6: t.needs_h6,
                    });
                }
            }
        }
        let bytes = REGION.min((bound as u64).saturating_mul(PAGE as u64));
        let commands = stand_in(bytes, &buffers, &kernels)?;
        let dag = Self::build(
            &GraphNodes::plain(nodes).reusing(reuse),
            &buffers,
            commands,
            &kernels,
            &SyncPool::new(SYNC_MANAGER, 0, 8, 0, 24)?,
            None,
            Signaling::tiled_windows(depth),
        )?;
        Ok(dag.image.len() / PAGE)
    }
}

// The smallest disjoint spans that hold every operand and declared reuse
// span. Validation then accepts any location inside HBM/SRAM and still
// checks all edges and overlapping writes.
fn operand_extents(nodes: &[Node], reuse: &[Span]) -> Result<Vec<Span>> {
    let hbm = Arena::hbm(u64::from(G2CF_HBM_VA_PREFIX_VAL) << 32, 1 << 40);
    let sram = Arena::sram(crate::arena::SRAM_BYTES);
    let spaces = [hbm, sram].map(|a| a.map(|a| a.backing()));
    let [hbm, sram] = spaces.map(|s| s.map_err(|_| PacketError::Address));
    let spaces = [hbm?, sram?];
    let mut spans = Vec::with_capacity(nodes.len() + reuse.len());
    for &r in reuse {
        if !spaces.iter().any(|s| s.contains(r)) {
            return Err(PacketError::Address);
        }
        spans.push(r);
    }
    for node in nodes {
        if let Operation::Tpc(t) = &node.op {
            // A launch must own its whole buffer, not only the view.
            spans.extend(t.views.iter().map(|v| v.descriptor.buffer));
        } else {
            spans.extend(
                validate::accesses(&node.op, &spaces)?
                    .into_iter()
                    .map(|a| a.span),
            );
        }
    }
    spans.sort_unstable_by_key(|s| s.address());
    let mut merged: Vec<Span> = vec![];
    for span in spans {
        match merged.last_mut() {
            Some(last) if last.overlaps(span) => {
                let end = (last.address() + last.bytes()).max(span.address() + span.bytes());
                let space = spaces
                    .iter()
                    .find(|s| s.contains(*last))
                    .ok_or(PacketError::Address)?;
                *last = space
                    .subspan(last.address() - space.address(), end - last.address())
                    .map_err(|_| PacketError::Address)?;
            }
            _ => merged.push(span),
        }
    }
    Ok(merged)
}

// Any part of the user range that the ARCs could see as command memory
// and that holds no operand or kernel. The highest ones are rarely used.
fn stand_in(bytes: u64, buffers: &[Span], kernels: &[KernelBinding]) -> Result<Span> {
    (0..=0xff)
        .rev()
        .filter_map(|i| {
            let base = (u64::from(G2CF_HBM_VA_PREFIX_VAL + i) << 32) | 0x5000_0000;
            Some(Arena::hbm(base, bytes).ok()?.backing())
        })
        .find(|s| {
            let free = |o: Span| !s.overlaps(o);
            buffers.iter().all(|&b| free(b)) && kernels.iter().all(|k| free(k.window))
        })
        .ok_or(PacketError::Address)
}
