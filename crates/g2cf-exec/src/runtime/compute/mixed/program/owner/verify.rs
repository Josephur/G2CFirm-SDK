// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent host checks for the V5 step, lifetime and feedback counters.
use super::*;

impl ProgramOwner<'_> {
    pub(super) fn credits_match(&self, mme: u32, tpc: u32, ci: u32, m: u32, t: u32) -> bool {
        mme == (self.total_mme_ops + m) * wire::MME_BYTES / wire::CREDIT_BYTES
            && tpc == (self.total_tpc_ops + t) * wire::TPC_BYTES / wire::CREDIT_BYTES
            && ci == ((mme + tpc) * 4) % wire::QUEUE_BYTES
    }

    pub(super) fn verify_trace(
        &self,
        prog: &CompiledProgram,
        tr: &wire::V5Trace,
        steps: u32,
        seq: u32,
    ) -> Result<()> {
        let m = steps * prog.counts.mme_per_step;
        let t = steps * prog.counts.tpc_per_step;
        let d = steps * prog.counts.edma_per_step;
        let wds = steps * (prog.compact_wds_per_step + prog.passthrough_wds_per_step);
        if tr.seq != seq
            || tr.steps != steps
            || tr.mme_ops != m
            || tr.tpc_ops != t
            || tr.edma_ops != d
            || tr.mme_wds != wds
            || tr.total_steps != self.total_steps + steps
            || tr.total_mme != self.total_mme_ops + m
            || tr.total_tpc != self.total_tpc_ops + t
            || tr.total_edma != self.total_edma + d
            || tr.total_mme_wds != self.total_mme_wds + wds
            || tr.fault_op != 0
            || tr.reserved != [0; 5]
            || tr.stream_prod != if prog.stream { steps } else { 0 }
            || tr.stream_cons > tr.stream_prod
            || tr.stream_prod - tr.stream_cons > abi::SLOTS
            || !self.credits_match(tr.mme_credits, tr.tpc_credits, tr.credit_ci, m, t)
        {
            return Err(format!("V5 trace mismatch {tr:#x?}").into());
        }
        Ok(())
    }

    // Immutable pages are in the owner's private allocation, disjoint
    // from all writable tensor and feedback views. Check at eviction.
    pub(super) fn verify_installed(&mut self) -> Result<()> {
        let Some((prog, direct)) = self.installed.take() else {
            return Ok(());
        };
        let l = self.layout;
        for (span, expected) in prog.mme_images.iter().chain(&prog.tpc_code) {
            self.verify_image(*span, expected, direct)?;
        }
        if !prog.compact_table_bytes.is_empty() {
            let mut table = prog.compact_table_bytes.clone();
            table.resize(l.compact_table.bytes() as usize, 0);
            self.verify_image(l.compact_table, &table, direct)?;
        }
        if prog.uses_tpc {
            let mut words = prog.tpc_list_words;
            words[1] = self.tpc_gen;
            words[tpc_indirect::TYPED_WORDS - 1] = self.tpc_gen;
            self.verify_image(l.tpc_patch, &bytes(&words), direct)?;
            self.verify_image(l.tpc_trigger, &tpc_trigger_page()?, direct)?;
        }
        Ok(())
    }

    // Read the implicit stock route positions before any Q0 worker is
    // started. Sorted slots can share a readback. Never accept padding
    // written by a TPC in lieu of a checked input.
    pub(super) fn verify_passthrough(&mut self, prog: &CompiledProgram) -> Result<()> {
        let mut last = None;
        let mut bytes = Vec::new();
        for slot in &prog.passthrough_slots {
            let offset = slot.address() - self.layout.data.address();
            let start = offset / PAGE * PAGE;
            if last != Some(start) {
                bytes = self.io.get(self.layout.data.subspan(start, PAGE)?)?;
                last = Some(start);
            }
            let at = (offset - start) as usize;
            if bytes.get(at..at + 4) != Some(&[0; 4]) {
                return Err("nonzero or misaligned stock route in a mixed Compact table".into());
            }
        }
        Ok(())
    }

    fn verify_image(&mut self, span: Span, expected: &[u8], direct: bool) -> Result<()> {
        if span.bytes() != expected.len() as u64 || !span.bytes().is_multiple_of(PAGE) {
            return Err("invalid resident image extent".into());
        }
        for (i, image) in expected.chunks_exact(PAGE as usize).enumerate() {
            self.verify_command_page(span.subspan(i as u64 * PAGE, PAGE)?, image, direct)?;
        }
        Ok(())
    }

    fn verify_command_page(&mut self, span: Span, expected: &[u8], direct: bool) -> Result<()> {
        if direct {
            if self.io.get(span)? != expected {
                return Err("changed V5 command page".into());
            }
            Ok(())
        } else {
            self.io.compare_page(span, expected)
        }
    }

    pub(super) fn verify_pages(
        &mut self,
        prog: &CompiledProgram,
        page: &[u32],
        ring: Option<&[u8]>,
        ctrl: &abi::Ctrl,
        direct: bool,
    ) -> Result<()> {
        let l = self.layout;
        self.verify_command_page(l.prog_page, &bytes(page), direct)?;
        let prefix = prog
            .feedback
            .map(|f| (f.first.bytes() as usize).next_multiple_of(wire::PREFIX_ALIGN));
        let flag = match prefix {
            Some(n) if !direct && self.io.caps() == wire::PREFIX_CAPS && n < PAGE as usize => {
                self.io.feedback_page(l.flag, n)?
            }
            _ => self.io.get(l.flag)?,
        };
        let feedback = prog.direct_feedback;
        let stop = feedback.stop_off as usize;
        let payload = (feedback.payload_off + (ctrl.count - 1) * feedback.payload_stride) as usize;
        if flag[stop..stop + 4] != ctrl.flag.to_le_bytes()
            || flag[payload..payload + 4] != ctrl.last_token.to_le_bytes()
        {
            return Err("V5 feedback differs from the final flag page".into());
        }
        if let (Some(image), Some(f)) = (ring, prog.feedback) {
            self.verify_command_page(l.ring, image, direct)?;
            let unchanged = flag[f.first.bytes() as usize..].iter().all(|&b| b == 0);
            if !unchanged {
                return Err("changed eDMA ring or feedback guard".into());
            }
        }
        Ok(())
    }
}

pub(super) fn terminal(
    prog: &CompiledProgram,
    c: &abi::Ctrl,
    options: ProgramOptions,
    tokens: &[u32],
    publications: usize,
    stop_sent: bool,
) -> Result<()> {
    let quota = prog.program_cmd(options)?.quota;
    let segments = c.count.div_ceil(quota) as usize;
    // A stop callback can land just after a pause. The final publication
    // then drains without a new step. A late request can race the limit.
    let boundary_stop = c.reason == wire::HOST_STOP
        && c.count.is_multiple_of(quota)
        && c.count < prog.limit
        && publications == segments + 1;
    let exit = match c.reason {
        abi::STOP => c.flag != 0,
        wire::HOST_STOP => stop_sent && prog.stream && c.flag == 0,
        abi::EOS => c.flag == 0 && c.last_token == options.eos,
        abi::LIMIT => c.count == prog.limit && c.flag == 0 && c.last_token != options.eos,
        _ => false,
    };
    if !exit
        || c.count == 0
        || c.count > prog.limit
        || tokens.len() != c.count as usize
        || tokens.last() != Some(&c.last_token)
        || tokens[..tokens.len() - 1].contains(&options.eos)
        || (segments != publications && !boundary_stop)
        || c.polls != c.count + publications as u32
        || c.gaps != c.count - 1
        || c.span == 0
        || c.gap_sum >= c.span
        || (c.gaps == 0 && (c.gap_sum | c.gap_min | c.gap_max) != 0)
        || (c.gaps != 0 && (c.gap_min == 0 || c.gap_max < c.gap_min || c.gap_max > c.gap_sum))
    {
        return Err(format!("inconsistent V5 termination {c:#x?}").into());
    }
    Ok(())
}

impl ProgramOwner<'_> {
    pub(super) fn verify_queues(
        &mut self,
        prog: &CompiledProgram,
        trace: &wire::V5Trace,
        steps: u32,
        last_seq: u32,
    ) -> Result<()> {
        let expected_mme = steps * prog.counts.mme_per_step;
        let expected_tpc = steps * prog.counts.tpc_per_step;
        self.verify_trace(prog, trace, steps, last_seq)?;
        for i in 0..wire::WORKERS {
            let delta = if i < 2 {
                expected_mme * wire::MME_BYTES
            } else {
                expected_tpc * wire::TPC_BYTES
            };
            let want = (self.ci[i] + delta) & (wire::QUEUE_BYTES - 1);
            if trace.ci[i] != want {
                return Err(format!(
                    "V5 Q0 CI mismatch worker {i}: got {} want {want}",
                    trace.ci[i]
                )
                .into());
            }
            self.ci[i] = want;
        }

        Ok(())
    }

    pub(super) fn verify_tpcs(
        &mut self,
        prog: &CompiledProgram,
        report: Option<&[tpc_indirect::Ctrl; wire::TPC_REPORT_COUNT]>,
        expected_tpc: u32,
    ) -> Result<()> {
        for (i, eng) in self.engines.iter_mut().enumerate() {
            let c = if let Some(r) = report {
                eng.accept_report(r[i], self.tpc_gen)?
            } else {
                eng.wait_ready(self.tpc_gen)?
            };
            if c.page != self.layout.tpc_patch.address() as u32
                || c.pool_lo != self.layout.shared.address() as u32
                || c.pool_hi != (self.layout.shared.address() >> 32) as u32
                || u64::from(c.pool_bytes) != self.layout.shared.bytes()
                || c.last_src_off | c.last_dst_off != 0
                || c.last_generation != self.tpc_gen
                || c.last_rows != prog.tpc_last_boxes()
                || c.dispatched != self.total_tpc_ops + expected_tpc
                || c.patched != c.dispatched
                || c.ecr | c.eret | c.efa | c.erstatus != 0
            {
                return Err(format!("TPC generation or active boxes mismatch: {c:?}").into());
            }
        }

        Ok(())
    }
}

pub(super) fn mme_progress(
    pair: &mut Pair,
    prog: &CompiledProgram,
    mme_before: [G2cfMmeCtrlV1; 2],
    steps: u32,
) -> Result<(u32, u32, u32)> {
    let mme_after = pair.read()?;
    if prog.compact_cfg.is_some() {
        let compact_total = steps * prog.compact_wds_per_step;
        let pass_total = steps * prog.passthrough_wds_per_step;
        let resets = prog.counts.mme_per_step == 1;
        let res = mme::pair::check_cursors(
            mme_before,
            mme_after,
            Some((resets, compact_total, pass_total)),
            0,
            prog.compact_wds_per_step,
        )?;
        pair.restore_passthrough()?;
        Ok(res)
    } else {
        let stock_wds = steps * prog.passthrough_wds_per_step;
        mme::pair::check_progress(mme_before, mme_after, None, stock_wds)
    }
}

// TIMER0 may wrap once. A short epoch retains all endpoints. For a
// longer one the last 64 steps bound the unobserved prefix.
pub(super) fn check_stamps(c: &abi::Ctrl, tr: &wire::V5Trace) -> Result<()> {
    if c.count == 0 || c.count != tr.steps || c.gaps != c.count - 1 || c.span > 0x4000_0000 {
        return Err("invalid V5 timing extent".into());
    }
    let first = c.count.saturating_sub(abi::SLOTS);
    let origin = tr.begin[first as usize & 63];
    let (mut last, mut sum, mut min, mut max) = (0, 0, u32::MAX, 0);
    for i in first..c.count {
        let slot = i as usize & 63;
        let begin = tr.begin[slot].wrapping_sub(origin);
        let end = tr.end[slot].wrapping_sub(origin);
        if (i != first && begin <= last) || end <= begin || end > c.span {
            return Err(format!("inconsistent V5 step stamps at {i}").into());
        }
        if i != first {
            let gap = begin - last;
            sum += gap;
            min = min.min(gap);
            max = max.max(gap);
        }
        last = end;
    }
    if c.count == 1 {
        min = 0;
    }
    if first == 0 {
        if (c.span, c.gap_sum, c.gap_min, c.gap_max) != (last, sum, min, max) {
            return Err("V5 timing disagrees with complete step trace".into());
        }
    } else {
        let omitted = c.gap_sum.checked_sub(sum).ok_or("short V5 gap total")? as u64;
        if c.gap_min > min
            || c.gap_max < max
            || omitted < u64::from(first) * u64::from(c.gap_min)
            || omitted > u64::from(first) * u64::from(c.gap_max)
            || omitted + u64::from(first) > u64::from(c.span - last)
        {
            return Err("V5 timing disagrees with retained step trace".into());
        }
    }
    Ok(())
}

pub(super) fn gaps(ctrl: &abi::Ctrl, trace: &wire::V5Trace, mhz: f64) -> (f64, f64) {
    let steps = ctrl.count;

    if steps > 1 && mhz > 0.0 {
        let mut gaps = Vec::with_capacity(steps.min(abi::SLOTS) as usize);
        let sample_n = steps.min(abi::SLOTS) as usize;
        for i in (steps as usize - sample_n + 1)..steps as usize {
            let prev_end = trace.end[(i - 1) & 63];
            let cur_beg = trace.begin[i & 63];
            gaps.push(cur_beg.wrapping_sub(prev_end) as f64 / mhz);
        }
        gaps.sort_by(|a, b| a.total_cmp(b));
        let mean = f64::from(ctrl.gap_sum) / (f64::from(ctrl.gaps.max(1)) * mhz);
        let p95 = gaps.get((gaps.len() * 95) / 100).copied().unwrap_or(mean);
        (mean, p95)
    } else {
        (0.0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stamps_match_wrapping_epoch_and_recycled_tail() {
        let mut tr = wire::V5Trace::from_words(&[0; wire::V5_TRACE_WORDS]);
        for n in 1..=1024u32 {
            let i = (n as usize - 1) & 63;
            tr.begin[i] = (n * 7).wrapping_sub(12);
            tr.end[i] = tr.begin[i].wrapping_add(5);
            tr.steps = n;
            let c = abi::Ctrl {
                count: n,
                span: n * 7 - 2,
                gaps: n - 1,
                gap_sum: 2 * (n - 1),
                gap_min: if n == 1 { 0 } else { 2 },
                gap_max: if n == 1 { 0 } else { 2 },
                ..Default::default()
            };
            check_stamps(&c, &tr).unwrap();
            assert!(
                check_stamps(
                    &abi::Ctrl {
                        gap_sum: c.gap_sum + 1,
                        ..c
                    },
                    &tr
                )
                .is_err()
            );
            assert!(check_stamps(&abi::Ctrl { span: 1, ..c }, &tr).is_err());
            if n <= 64 {
                for bad in [
                    abi::Ctrl {
                        span: c.span + 1,
                        ..c
                    },
                    abi::Ctrl { gap_max: 3, ..c },
                    abi::Ctrl { gap_min: 1, ..c },
                ] {
                    assert!(check_stamps(&bad, &tr).is_err());
                }
            }
        }
    }
}
