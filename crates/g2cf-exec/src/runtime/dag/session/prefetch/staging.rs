// SPDX-License-Identifier: MIT OR Apache-2.0
//! Select optional copies consumed within the same dispatch.
use super::*;

/// One measured alternative to reading all B operands directly from HBM.
/// Each invocation copies the selected inputs once, including the first call.
/// Use [WeightPlacement] for inputs kept resident across separate calls.
#[derive(Debug, Clone, Copy)]
pub struct WeightStaging<'a> {
    /// One or two independent `[HBM B, SRAM scratch]` pairs, in transfer order.
    /// Both spans must cover the physical B footprint through the last
    /// element of the last row. Pitched B copies skip inter-row padding.
    /// Row widths and pitches must be multiples of 128 bytes. A pitched
    /// copy may have at most 1,280 rows. Dense copies have no row limit.
    pub bindings: &'a [[Span; 2]],
    /// Whole call time including the copies, consumers and completion checks.
    /// Measure every option with the same workload and completion policy.
    pub elapsed: Duration,
}

/// One measured schedule for overlapping a weight copy with its early readers.
/// The same binding may be measured with several different switch points.
#[derive(Debug, Clone, Copy)]
pub struct WeightSchedule<'a> {
    /// The spans and elapsed time for this particular schedule.
    pub measured: WeightStaging<'a>,
    /// Per binding, how many exact B matches should keep reading HBM.
    /// Zero selects SRAM from the first match. At least one match per
    /// binding must remain to consume the copy.
    pub direct_uses: &'a [usize],
}

impl WeightStaging<'_> {
    /// Return the index of the cheapest measured option, or `None` for direct
    /// HBM. A tie favors HBM, then the earliest entry. Checks timing and pair
    /// count only. Preparation checks bindings against the original graph.
    pub fn fastest(direct: Duration, choices: &[Self]) -> Result<Option<usize>> {
        Self::best(direct, choices.iter().copied())
    }

    fn best(direct: Duration, choices: impl Iterator<Item = Self>) -> Result<Option<usize>> {
        if direct.is_zero() {
            return Err("missing direct HBM timing".into());
        }
        let mut best = direct;
        let mut selected = None;
        for (i, choice) in choices.enumerate() {
            if choice.elapsed.is_zero() || !(1..=2).contains(&choice.bindings.len()) {
                return Err("expected timing and one or two staging bindings".into());
            }
            if choice.elapsed < best {
                best = choice.elapsed;
                selected = Some(i);
            }
        }
        Ok(selected)
    }
}

impl WeightSchedule<'_> {
    /// Same comparison as [WeightStaging::fastest]. The graph must be bound
    /// to check that each switch point leaves at least one SRAM reader.
    pub fn fastest(direct: Duration, choices: &[Self]) -> Result<Option<usize>> {
        if choices
            .iter()
            .any(|c| c.direct_uses.len() != c.measured.bindings.len())
        {
            return Err("expected one direct-use count per staging binding".into());
        }
        WeightStaging::best(direct, choices.iter().map(|c| c.measured))
    }
}

impl DagBinder<'_> {
    /// Prepare nodes for a calibration run. With no pairs, pass the result
    /// to [DagSession::prepare_long_pipeline]. For one or two pairs, use
    /// [DagSession::prepare_edma_pipeline]. Each binding
    /// is an exact `[HBM B, unused SRAM scratch]` pair. Put nodes in execution
    /// order, with control edges expressed in the original node numbering.
    pub fn stage_weights(&self, nodes: Vec<Node>, pairs: &[[Span; 2]]) -> Result<Vec<Node>> {
        self.stage_weights_after(nodes, pairs, immediate(pairs)?)
    }

    /// Like [Self::stage_weights], but issue each copy at dispatch while
    /// leaving the first `direct_uses[i]` matches of `pairs[i]` on HBM.
    /// Count only exact B operands of ordinary matrix products in node
    /// order. Control edges, other operands and the data dependencies of
    /// early readers are preserved. Even the early matches must agree
    /// with the staged view's element type and any non-dense row geometry.
    /// This permits overlap without assuming it.
    pub fn stage_weights_after(
        &self,
        nodes: Vec<Node>,
        pairs: &[[Span; 2]],
        direct_uses: &[usize],
    ) -> Result<Vec<Node>> {
        self.state.check_healthy()?;
        stage(
            nodes,
            &self.state.data_buffers,
            self.state.sram_backing,
            pairs,
            direct_uses,
        )
    }
}

// Keep the original immediate-placement API source compatible.
fn immediate(pairs: &[[Span; 2]]) -> Result<&'static [usize]> {
    [0, 0]
        .get(..pairs.len())
        .ok_or_else(|| "expected at most two staging bindings".into())
}

impl DagSession {
    /// Bind an ordinary HBM graph once and upload only the fastest measured
    /// plan. Supply operations in execution order with any mandatory control
    /// edges. Data edges are inferred as in [DagBinder::with_data_dependencies].
    ///
    /// Without a winning copy plan, use [Self::prepare_long_pipeline]. A
    /// winning plan prepends one or two root transfers and rebinds every
    /// exact B match to that scratch span. All other operands keep their
    /// original addresses. Scratch must be unused by the original graph,
    /// and the selected inputs cannot be written by it. The same bytes are
    /// copied afresh on every run, so no residency or invalidation is needed.
    ///
    /// The staged path has the limits of [Self::prepare_edma_pipeline].
    /// Bindings of all alternatives are checked. Only the selected graph
    /// is lowered and uploaded. Unsupported selections fail before submission. Use
    /// explicit eDMA nodes for mandatory copies.
    pub fn prepare_weight_staging(
        &mut self,
        direct: Duration,
        choices: &[WeightStaging<'_>],
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        let choices = choices
            .iter()
            .map(|&measured| {
                Ok(WeightSchedule {
                    measured,
                    direct_uses: immediate(measured.bindings)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        self.prepare_weight_schedule(direct, &choices, bind)
    }

    /// Choose between direct reads, immediate staging and staging after a
    /// measured number of direct reads. Uses [Self::prepare_weight_staging]'s
    /// validation and tie rules. Calibrate each alternative separately using
    /// [DagBinder::stage_weights_after] with its own per-binding counts.
    /// Copies always start at the root. Only consumer addresses change.
    /// This policy is opt-in because each switch point needs calibration
    /// and extra HBM reads can compete with the copy itself.
    pub fn prepare_weight_schedule(
        &mut self,
        direct: Duration,
        choices: &[WeightSchedule<'_>],
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        let selection = WeightSchedule::fastest(direct, choices)?;
        let policy = if selection.is_some() {
            Fusion::EdmaRetire
        } else {
            Fusion::LongPipeline
        };
        self.prepare_optimized(policy, |binder| {
            select_nodes(
                bind(binder)?,
                &binder.state.data_buffers,
                binder.state.sram_backing,
                choices,
                selection,
            )
        })
    }
}

fn select_nodes(
    nodes: Vec<Node>,
    buffers: &[Span],
    sram: Span,
    choices: &[WeightSchedule<'_>],
    selection: Option<usize>,
) -> Result<Vec<Node>> {
    // Avoid silently accepting a bad scratch range until the timings change.
    // Build no command image and allocate no device storage for the losers.
    for (index, choice) in choices.iter().enumerate() {
        if Some(index) != selection {
            stage(
                nodes.clone(),
                buffers,
                sram,
                choice.measured.bindings,
                choice.direct_uses,
            )?;
        }
    }
    match selection {
        Some(i) => stage(
            nodes,
            buffers,
            sram,
            choices[i].measured.bindings,
            choices[i].direct_uses,
        ),
        None => stage(nodes, buffers, sram, &[], &[]),
    }
}

fn stage(
    nodes: Vec<Node>,
    buffers: &[Span],
    sram: Span,
    pairs: &[[Span; 2]],
    direct_uses: &[usize],
) -> Result<Vec<Node>> {
    if pairs.len() > 2 || pairs.len() != direct_uses.len() {
        return Err("expected at most two staging bindings with one count each".into());
    }
    if nodes.iter().any(|n| {
        !matches!(
            n.op,
            Operation::Gemm(_) | Operation::Fp32(_) | Operation::Tpc(_)
        )
    }) {
        return Err("weight staging requires ordinary products and TPC operations".into());
    }
    // Validate original indices *before* prepending any copies. Keep caller
    // control edges even where changing a B address removes a memory alias.
    let mut nodes = Dag::with_data_dependencies(nodes, buffers)?;
    if pairs.is_empty() {
        return Ok(nodes);
    }
    let access = packets::dag::flight_accesses(&nodes, buffers)?;
    for &[src, dst] in pairs {
        if access
            .iter()
            .any(|&(span, write)| span.overlaps(dst) || write && span.overlaps(src))
        {
            return Err("staging requires unused scratch and read-only weights".into());
        }
    }
    let count = nodes.len();
    let replacements = weight_copies(&mut nodes, pairs, sram, CopyScope::Consumer(direct_uses))?;
    for (index, op) in replacements {
        nodes[index].op = op;
    }
    for node in &mut nodes[..count] {
        for parent in &mut node.after {
            *parent += pairs.len();
        }
    }
    nodes.rotate_right(pairs.len());
    // Only actual readers wait for the new copies. Earlier independent
    // products may start immediately while those copies are in flight.
    Ok(Dag::with_data_dependencies(nodes, buffers)?)
}

#[cfg(test)]
mod tests;
