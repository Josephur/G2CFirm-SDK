// SPDX-License-Identifier: MIT OR Apache-2.0
//! Two narrow products sharing one MME work descriptor and one dependency set.

use super::*;
use std::collections::BTreeMap;

/// Bind the second matrix engine to a different product at a GEMM node.
///
/// The first product is the node's [Operation::Gemm]. Both products must
/// use exactly the same A matrix, with separate B and C matrices. Each
/// matrix is dense BF16, B is K×N, and every base is 128-byte aligned.
/// Both products have 1–64 rows, K in 64–8192 (a multiple of 64), and
/// independently chosen widths of 1–256 columns. The alignment rule
/// conservatively keeps the buffers on separate cache lines.
///
/// The two results share one completion. Include every predecessor of
/// either product in the node's dependencies and make both sets of readers
/// depend on it. In a Compact graph the node occupies **one** zero route
/// word. Recompute all subsequent slot positions when combining nodes.
///
/// This is explicit because a consumer of the smaller product may now
/// have to wait longer, and existing callers can use the two completions
/// independently. Pair bindings require [Dag::new_parallel_gemms] or
/// `DagSession::prepare_parallel_gemms`. Flights, weight staging,
/// prefetch and compute eDMA graphs do not accept these bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParallelGemm {
    /// Index of the primary GEMM in the final node slice.
    pub node: usize,
    /// Product executed by the second engine.
    pub second: Gemm,
}

pub(crate) struct GraphNodes<'a> {
    pub(crate) nodes: &'a [Node],
    pub(super) parallel: Plan,
    // Caller-declared scratch whose bytes may be rewritten in order.
    pub(crate) reuse: &'a [Span],
}

impl<'a> GraphNodes<'a> {
    pub(crate) fn plain(nodes: &'a [Node]) -> Self {
        Self {
            nodes,
            parallel: Plan::default(),
            reuse: &[],
        }
    }

    pub(crate) fn new(nodes: &'a [Node], pairs: &[ParallelGemm]) -> Result<Self> {
        Ok(Self {
            nodes,
            parallel: Plan::new(nodes, pairs)?,
            reuse: &[],
        })
    }

    /// Admit ordered rewrites inside these spans (see [Dag::with_tiled_reuse]).
    pub(crate) fn reusing(mut self, reuse: &'a [Span]) -> Self {
        self.reuse = reuse;
        self
    }
}

// Single assignment makes the primary output address unique. Keep the
// complete primary as well, so a different operation cannot select a peer
// by address alone. The map exists only during compilation.
#[derive(Clone)]
struct Binding {
    primary: Gemm,
    second: Gemm,
    emitted: u8,
}

#[derive(Clone, Default)]
pub(super) struct Plan(BTreeMap<u64, Binding>);

impl Plan {
    pub(super) fn new(nodes: &[Node], pairs: &[ParallelGemm]) -> Result<Self> {
        if pairs.len() > nodes.len() || pairs.len() > validate::MAX_WINDOWED_NODES {
            return Err(PacketError::Length);
        }
        let mut plan = Self::default();
        for &ParallelGemm { node, second } in pairs {
            let Some(Operation::Gemm(primary)) = nodes.get(node).map(|n| &n.op) else {
                return Err(PacketError::Job);
            };
            let primary = *primary;
            for g in [primary, second] {
                let [m, k, n] = g.dimensions();
                if !(1..=64).contains(&m)
                    || !(64..=8192).contains(&k)
                    || k % 64 != 0
                    || !(1..=256).contains(&n)
                    || g.input() != Input::Bf16
                    || g.b_layout() != BLayout::Kn
                    || g.row_strides() != [k, n, n]
                    || g.tile_count() != 1
                {
                    return Err(PacketError::Job);
                }
                if g.matrix_spans().iter().any(|&(a, _)| a % 128 != 0) {
                    return Err(PacketError::Address);
                }
                let active = g.descriptor(0, 0, 0).map_err(|_| PacketError::Job)?;
                engine::validate_stock_mme_descriptor(active.words())?;
            }
            if primary.dimensions()[..2] != second.dimensions()[..2]
                || primary.matrix_spans()[0] != second.matrix_spans()[0]
            {
                return Err(PacketError::Address);
            }
            let key = primary.matrix_spans()[2].0;
            if plan
                .0
                .insert(
                    key,
                    Binding {
                        primary,
                        second,
                        emitted: 0,
                    },
                )
                .is_some()
            {
                return Err(PacketError::Job);
            }
        }
        Ok(plan)
    }

    pub(super) fn accesses(
        &self,
        op: &Operation,
        buffers: &[Span],
    ) -> Result<Vec<validate::Access>> {
        let mut views = validate::accesses(op, buffers)?;
        if self.is_empty() {
            return Ok(views);
        }
        if let Operation::Gemm(g) = op {
            if let Some(pair) = self.0.get(&g.matrix_spans()[2].0) {
                if *g != pair.primary {
                    return Err(PacketError::Address);
                }
                let second = validate::accesses(&Operation::Gemm(pair.second), buffers)?;
                // Share only A. In particular neither B can alias the
                // other engine's stores, even for a sub-line output.
                if views.len() != 3 || second.len() != 3 || views[0].span != second[0].span {
                    return Err(PacketError::Address);
                }
                views.extend(second.into_iter().skip(1));
                for (i, v) in views.iter().enumerate() {
                    if !v.dense || views[..i].iter().any(|p| p.span.overlaps(v.span)) {
                        return Err(PacketError::Address);
                    }
                }
            }
        }
        Ok(views)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn descriptor(
        &mut self,
        g: &Gemm,
        tile: u32,
        engine: usize,
    ) -> Result<g2cf_mme_desc::Descriptor> {
        if self.is_empty() {
            return g
                .descriptor(tile, engine as u32, 0)
                .map_err(|_| PacketError::Job);
        }
        let (plan, plane) = if let Some(pair) = self.0.get_mut(&g.matrix_spans()[2].0) {
            if tile != 0 || engine > 1 || *g != pair.primary || pair.emitted & (1 << engine) != 0 {
                return Err(PacketError::Job);
            }
            pair.emitted |= 1 << engine;
            // At this geometry the second plane is normally clipped.
            // Select the active plane for each independent weight/output
            // pair. The two stock completion fields stay unchanged.
            ([pair.primary, pair.second][engine], 0)
        } else {
            (*g, engine as u32)
        };
        plan.descriptor(tile, plane, 0)
            .map_err(|_| PacketError::Job)
    }

    pub(super) fn finish(&mut self) -> Result<()> {
        if self.0.values().any(|pair| pair.emitted != 3) {
            return Err(PacketError::Sync);
        }
        self.0.clear();
        Ok(())
    }
}

impl Dag {
    /// Build the stock subset of [Self::new_mixed_pipeline] with explicit
    /// [ParallelGemm] bindings. Provide all dependencies, or infer tensor
    /// edges with [Self::with_parallel_dependencies] using the same pairs.
    pub fn new_parallel_gemms(
        nodes: &[Node],
        pairs: &[ParallelGemm],
        buffers: &[Span],
        commands: Span,
        kernels: &[(Span, &Authenticated<'_>)],
        pool: &SyncPool,
    ) -> Result<Self> {
        let bindings: Vec<_> = kernels
            .iter()
            .map(|&(w, k)| KernelBinding::from_authenticated(w, k))
            .collect();
        Self::build(
            &GraphNodes::new(nodes, pairs)?,
            buffers,
            commands,
            &bindings,
            pool,
            None,
            Signaling::Fused {
                table: None,
                depth: 0,
                policy: Fusion::MixedPipeline,
            },
        )
        .inspect(|dag| dag.check_page_bound(nodes))
    }
}
