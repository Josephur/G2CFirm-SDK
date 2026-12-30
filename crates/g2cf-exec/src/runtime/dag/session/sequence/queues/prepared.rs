// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reuse exactly the checked one-shot marker programs. An independent
//! device-clock bracket makes old timestamp slots invalid on each replay.
use super::*;
use crate::runtime::dag::attribution::AttributedQueues;

/// One resident sequence with separate marker pages for every occurrence.
/// Release with [`DagSession::release_queue_trace`] or reset the command pool.
/// The borrow keeps the original programs alive, including their recipes.
///
/// ```compile_fail
/// use g2cf_exec::runtime::dag::{DagSession, PreparedDag};
/// fn early_release(session: &mut DagSession, dag: PreparedDag) {
///     let plan = session.prepare_queue_trace(&[&dag]).unwrap();
///     session.release(dag).unwrap();
///     session.release_queue_trace(plan).unwrap();
/// }
/// ```
pub struct PreparedQueueTrace<'p> {
    programs: Vec<&'p PreparedDag>,
    image: QueueImage,
    templates: Vec<Template>,
    last_marker: Option<u64>,
    last_words: Vec<[u32; 2]>,
    first: usize,
    slot_id: u64,
}

// All inputs of dag_ccb / dag_windows which can affect encoded bytes
// or admission, apart from the immutable graph and the changing CG target.
// Ccb::new checks PI alignment and uses only the offset in a 256 B fetch.
#[derive(Clone, Copy, PartialEq, Eq)]
struct EncodingKey {
    fetch_offset: u32,
    stream: u32,
    alignment: [u32; 2],
    completions: [u32; 2],
    depth: u32,
    index: u32,
    tdr: bool,
    force_order: u32,
}

pub(super) struct Template {
    key: EncodingKey,
    last: Ccb,
    prefix: Vec<Ccb>,
}

impl EncodingKey {
    fn from_session(s: &Session) -> Self {
        let info = &s.compute.info;
        let cg = s.compute.completion();
        Self {
            fetch_offset: info.current_pi % 256,
            stream: info.index,
            alignment: [info.command_alignment, info.submission_alignment],
            completions: [s.mme.num_completions, s.tpc.num_completions],
            depth: s.compute.state.sos_num,
            index: cg.index,
            tdr: cg.tdr,
            force_order: cg.force_order_inc,
        }
    }
}

impl Template {
    pub(super) fn new(s: &Session, graph: &Dag) -> Result<Self> {
        let (last, prefix) = s.encode_graph(graph)?;
        Ok(Self {
            key: EncodingKey::from_session(s),
            last,
            prefix,
        })
    }

    #[cfg(test)]
    pub(super) fn from_test_ccb(last: Ccb) -> Self {
        Self {
            key: EncodingKey {
                fetch_offset: 0,
                stream: 1,
                alignment: [256, 4],
                completions: [4, 24],
                depth: 128,
                index: 1,
                tdr: true,
                force_order: 1,
            },
            last,
            prefix: Vec::new(),
        }
    }

    pub(super) fn replay(&mut self, s: &Session, graph: &Dag) -> Result<(Ccb, Vec<Ccb>)> {
        self.select(
            EncodingKey::from_session(s),
            s.compute.state.current_value,
            graph.increments(),
            || s.encode_graph(graph),
        )
    }

    fn select(
        &mut self,
        key: EncodingKey,
        current: u64,
        increments: u32,
        encode: impl FnOnce() -> Result<(Ccb, Vec<Ccb>)>,
    ) -> Result<(Ccb, Vec<Ccb>)> {
        current
            .checked_add(u64::from(increments))
            .ok_or("DAG target overflow")?;
        if self.key != key {
            let (last, prefix) = encode()?;
            *self = Self { key, last, prefix };
        }
        Ok((
            self.last.copy_for_worker_trace(),
            self.prefix.iter().map(Ccb::copy_for_worker_trace).collect(),
        ))
    }
}

/// Checked queue coverage and independent device/host clock samples.
/// The driver takes the host sample just after reading the device counter.
/// These clocks are suitable for rate calibration across captures. Neither
/// the bracket nor the queue markers measure arithmetic utilization.
#[derive(Debug)]
pub struct QueueCapture {
    pub queues: QueueProfile,
    /// Raw PSOC device ticks immediately before and after the checked sequence.
    pub device_ticks: [u64; 2],
    /// Paired Linux raw monotonic host times in nanoseconds.
    pub host_ns: [u64; 2],
}

impl PreparedQueueTrace<'_> {
    /// Number of command pages held in addition to the original programs.
    pub fn command_pages(&self) -> usize {
        (self.image.scratch.bytes() / PAGE) as usize
    }

    fn validate(&self, state: &ResidentState) -> Result<()> {
        state.validate_sequence(&self.programs)?;
        if self.templates.len() != self.programs.len()
            || self.image.commands.len() != self.programs.len()
            || !state
                .shared
                .is_slot_live(self.first, self.command_pages(), self.slot_id)
        {
            return Err("invalid queue trace reservation".into());
        }
        Ok(())
    }
}

impl ResidentState {
    // Place the image just above the highest live page so every recipe
    // offset is positive. Leave the remaining tail free for one-shot use.
    pub(super) fn queue_space(&self, count: usize) -> Result<(usize, Span)> {
        let owners = &self.shared.page_owner;
        let first = owners.iter().rposition(|&id| id != 0).map_or(0, |i| i + 1);
        if count == 0 || count > owners.len() - first {
            return Err("insufficient trailing pages for resident queue trace".into());
        }
        Ok((
            first,
            self.shared
                .backing
                .subspan(first as u64 * PAGE, count as u64 * PAGE)?,
        ))
    }
}

// Preserve the diagnostic on the error path only. In particular, distinguish
// a surviving slot from an entire capture outside its PSOC bracket. Neither
// is usable, even if the queue endpoints were internally monotonic.
pub(super) fn checked_intervals<T>(
    before: u64,
    after: u64,
    items: &[T],
    info: impl Fn(&T) -> (usize, usize, u32, Interval),
) -> Result<Coverage> {
    trace::analyze_bounded(before, after, items.iter().map(|w| info(w).3)).map_err(|error| {
        let span = after.wrapping_sub(before);
        let mut invalid = items
            .iter()
            .map(&info)
            .filter(|(_, _, _, iv)| !iv.inside_bracket(before, span));
        let Some((program, dispatch, rank, iv)) = invalid.next() else {
            return error.into();
        };
        let count = 1 + invalid.count();
        format!(
            "{error}, device ticks {before}..{after}, {count}/{} intervals outside, first program {program} dispatch {dispatch} {:?} rank {rank} ticks {}..{}",
            items.len(),
            iv.engine,
            iv.start,
            iv.end
        )
        .into()
    })
}

fn checked_coverage(before: u64, after: u64, workers: &[WorkerInterval]) -> Result<Coverage> {
    checked_intervals(before, after, workers, |w| {
        (w.program, w.dispatch, w.rank, w.interval)
    })
}

pub(super) fn advance(previous: Option<u64>, coverage: &Coverage) -> Result<u64> {
    // This test depends only on the two QMAN captures. Even if the PSOC
    // bracket were skewed, no sample can survive from the previous call.
    if let Some(end) = previous {
        let gap = coverage.origin.wrapping_sub(end);
        if gap == 0 || gap >= 1 << 63 {
            return Err("worker sample overlaps an earlier capture".into());
        }
    }
    Ok(coverage.origin.wrapping_add(coverage.span_ticks))
}

impl DagSession {
    /// Run the same sealed commands as [Self::run_prepared_queues] once.
    /// After the drain, associate each interval with the borrowed programs
    /// of this capture and account for overlaps and gaps. The result borrows
    /// the original DAGs, leaving the trace available for another execution.
    pub fn run_attributed_queues<'p>(
        &mut self,
        plan: &mut PreparedQueueTrace<'p>,
    ) -> Result<AttributedQueues<'p>> {
        plan.validate(&self.state)?;
        let locations = AttributedQueues::locations(&plan.programs)?;
        let capture = self.run_prepared_queues(plan)?;
        AttributedQueues::from_capture(&plan.programs, locations, capture)
            .inspect_err(|_| self.taint_and_restore())
    }

    /// Execute the marked sequence once, retaining both host publication
    /// intervals and dispatch-level queue coverage. Match by program occurrence
    /// and window. These clocks have different origins. Queue coverage includes
    /// waits and cannot be added to host durations or interpreted as engine work.
    /// Use [Self::run_window_timeline] for an unmarked control.
    pub fn run_queue_timeline<'p>(
        &mut self,
        plan: &mut PreparedQueueTrace<'p>,
    ) -> Result<WindowTimeline<AttributedQueues<'p>>> {
        plan.validate(&self.state)?;
        let locations = AttributedQueues::locations(&plan.programs)?;
        let mut samples = timeline::samples_for(&plan.programs)?;
        let capture = self.replay_queues(plan, |t| samples.push(t))?;
        let windows = timeline::windows(&plan.programs, &capture.queues.profile, samples)
            .inspect_err(|_| self.taint_and_restore())?;
        let trace = AttributedQueues::from_capture(&plan.programs, locations, capture)
            .inspect_err(|_| self.taint_and_restore())?;
        Ok(WindowTimeline { trace, windows })
    }

    /// Compile, upload and read back the same worker markers as
    /// [`Self::run_sequence_queues`] once, without running the sequence.
    /// Sum [`PreparedDag::resident_queue_trace_pages`] over all occurrences for the
    /// required contiguous scratch space. Time-sync is opt-in and read-only.
    pub fn prepare_queue_trace<'p>(
        &mut self,
        programs: &[&'p PreparedDag],
    ) -> Result<PreparedQueueTrace<'p>> {
        self.validate_for_execution(programs)?;
        self.state.clear_carried_idle();
        let pages = page_count(programs, true)?;
        let (first, scratch) = self.state.queue_space(pages)?;
        let id = self.state.next_slot_id;
        let next = id.checked_add(1).ok_or("slot id overflow")?;
        let mut templates = Vec::with_capacity(programs.len());
        let image = QueueImage::build(programs, scratch, true, |g| {
            templates.push(Template::new(&self.session, g)?);
            Ok(())
        })?;
        read_clock(&self.session)?;
        image
            .stage(&mut self.session)
            .inspect_err(|_| self.taint_and_restore())?;
        self.state.shared.commit_command_slot(first, pages, id)?;
        self.state.next_slot_id = next;
        Ok(PreparedQueueTrace {
            programs: programs.to_vec(),
            image,
            templates,
            last_marker: None,
            last_words: Vec::new(),
            first,
            slot_id: id,
        })
    }

    /// Execute the bound sequence once, marking every work-bearing list and
    /// virtual rank. No trace uploads or DMA between publications. After
    /// drain, read back every page and reject stale or missing samples, bad
    /// order and changes to any guard or command. A capture error after
    /// publication taints the session. Earlier writes may already be visible.
    pub fn run_prepared_queues(
        &mut self,
        plan: &mut PreparedQueueTrace<'_>,
    ) -> Result<QueueCapture> {
        self.replay_queues(plan, |_| {})
    }

    fn replay_queues(
        &mut self,
        plan: &mut PreparedQueueTrace<'_>,
        observe: impl FnMut((u32, Timing)),
    ) -> Result<QueueCapture> {
        plan.validate(&self.state)?;
        // Registration and command capacity may have changed since binding.
        // A refusal here has not touched the device or dirtied marker pages.
        self.validate_execution_capacity::<false>(&plan.programs)?;
        let image = &plan.image;
        let before = read_clock(&self.session)?;
        let result = (|| {
            let profile = self.profile_sequence_with::<false>(
                &plan.programs,
                Some(&image.commands),
                |i, s, g| plan.templates[i].replay(s, g),
                observe,
            )?;
            let after = read_clock(&self.session)?;
            let clock = Bracket::new(&before, &after)?;
            let workers = image.read_workers(&mut self.session, clock, &plan.last_words)?;
            let coverage = checked_coverage(before.device_time, after.device_time, &workers)?;
            plan.last_marker = Some(advance(plan.last_marker, &coverage)?);
            plan.last_words.clear();
            plan.last_words.extend(
                workers
                    .iter()
                    .map(|w| [w.interval.start as u32, w.interval.end as u32]),
            );
            Ok(QueueCapture {
                queues: QueueProfile {
                    profile,
                    workers,
                    coverage,
                },
                device_ticks: [before.device_time, after.device_time],
                host_ns: [before.host_time, after.host_time],
            })
        })();
        if self.state.needs_trace_restore(&result) {
            self.taint_and_restore();
        }
        result
    }

    /// Return the resident marker pages without releasing any original DAG.
    pub fn release_queue_trace(&mut self, plan: PreparedQueueTrace<'_>) -> Result<()> {
        plan.validate(&self.state)?;
        self.state.clear_carried_idle();
        self.state
            .shared
            .release_command_slot(plan.first, plan.command_pages(), plan.slot_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::dag::session::tests::{make_state, prepare_offline};
    use g2cf_mme_desc::{Bf16Matrix, Gemm};

    fn check_encoding(graph: &Dag) -> Template {
        let mut key = EncodingKey {
            fetch_offset: 0,
            stream: 1,
            alignment: [256, 4],
            completions: [4, 24],
            depth: 128,
            index: 1,
            tdr: true,
            force_order: 1,
        };
        let build = |k: EncodingKey, pi: u32| -> Result<(Ccb, Vec<Ccb>)> {
            let builder = Ccb::new(pi, k.alignment[0], k.alignment[1])?;
            let cg = crate::packets::Completion {
                index: k.index,
                tdr: k.tdr,
                force_order_inc: k.force_order,
            };
            Ok((
                graph.enqueue(builder, k.stream, cg, k.completions, k.depth)?,
                Vec::new(),
            ))
        };
        let (last, prefix) = build(key, 0).unwrap();
        let mut template = Template { key, last, prefix };
        let inc = graph.increments();
        for quantum in [1, 4, 16, 64, 256] {
            key.alignment[1] = quantum;
            for offset in (0..256).step_by(quantum.max(4) as usize) {
                let pi = (u32::MAX - 255) + offset;
                key.fetch_offset = offset;
                let (fresh, _) = build(key, pi).unwrap();
                let (prepared, _) = template.select(key, 23, inc, || build(key, pi)).unwrap();
                assert_eq!(prepared.finish().unwrap(), fresh.finish().unwrap());
                let (reused, _) = template
                    .select(key, 24, inc, || panic!("unchanged fetch offset"))
                    .unwrap();
                let (wrapped, _) = build(key, pi.wrapping_add(256)).unwrap();
                assert_eq!(reused.finish().unwrap(), wrapped.finish().unwrap());
            }
        }
        for changed in [
            EncodingKey { stream: 2, ..key },
            EncodingKey { index: 0, ..key },
            EncodingKey { tdr: false, ..key },
            EncodingKey { depth: 64, ..key },
            EncodingKey {
                completions: [4, 23],
                ..key
            },
            EncodingKey {
                force_order: 0,
                ..key
            },
            EncodingKey {
                alignment: [32, 4],
                ..key
            },
        ] {
            assert!(
                template
                    .select(changed, 0, inc, || Err("must rebuild".into()))
                    .is_err()
            );
        }
        assert!(template.select(key, u64::MAX, inc, || panic!()).is_err());
        template
    }

    #[test]
    fn repeated_program_reservations_and_stale_samples() {
        let mut state = make_state(4 << 20, MIN_SHARED_BYTES);
        let mut matrix = || {
            let buf = state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap();
            Bf16Matrix::new(buf.address(), buf.bytes(), 64)
        };
        let a = matrix();
        let b = matrix();
        let nodes = [0, 1].map(|i| Node {
            op: Operation::Gemm(Gemm::bf16(64, 64, 64, a, b, matrix()).unwrap()),
            after: if i == 1 { vec![0] } else { vec![] },
        });
        let p = prepare_offline(&mut state, &nodes).unwrap();
        let programs = vec![&p, &p];
        let locations = AttributedQueues::locations(&programs).unwrap();
        assert_eq!(locations.len(), 4);
        assert_eq!(locations[2].program, 1);
        assert_eq!(locations[2].nodes, &[0]);
        assert_eq!(page_count(&programs, false).unwrap(), 4);
        let pages = page_count(&programs, true).unwrap();
        assert_eq!(pages, 4);
        let free = state.shared.free_command_pages();
        assert!(state.queue_space(0).is_err());
        assert!(state.queue_space(free + 1).is_err());
        let (first, scratch) = state.queue_space(pages).unwrap();
        assert!(!p.command_span().overlaps(scratch));
        assert!(QueueImage::build(&programs, scratch, true, |_| Err("refused".into())).is_err());
        assert_eq!(state.shared.free_command_pages(), free);
        let image = QueueImage::build(&programs, scratch, true, |_| Ok(())).unwrap();
        assert_eq!(image.slots.len(), 8);
        let slot_id = state.next_slot_id;
        let templates = image.commands.iter().map(check_encoding).collect();
        let plan = PreparedQueueTrace {
            programs,
            first,
            image,
            slot_id,
            templates,
            last_marker: None,
            last_words: Vec::new(),
        };
        assert!(plan.validate(&state).is_err());
        state
            .shared
            .commit_command_slot(first, pages, slot_id)
            .unwrap();
        plan.validate(&state).unwrap();
        assert!(
            plan.validate(&make_state(4 << 20, MIN_SHARED_BYTES))
                .is_err()
        );
        assert!(state.queue_space(free - pages + 1).is_err());
        assert!(!state.trace_scratch(free - pages).unwrap().overlaps(scratch));
        let mut raw = plan.image.bytes.clone();
        for (i, &(program, slot)) in plan.image.slots.iter().enumerate() {
            assert_eq!(program, i / 4);
            for j in [0, 1] {
                let offset = slot.offset + 128 * j;
                let tick = 10 + (2 * i + j) as u64;
                raw[offset..offset + 8].copy_from_slice(&tick.to_le_bytes());
            }
        }
        let parsed = parse_workers(
            Bracket::wrap_fixture(),
            &[],
            &plan.image.slots,
            &raw,
            &plan.image.bytes,
        )
        .unwrap();
        let check = |start| checked_coverage(start, 30, &parsed);
        let coverage = check(9).unwrap();
        assert_eq!(coverage.span_ticks, 15);
        assert_eq!(advance(None, &coverage).unwrap(), 25);
        assert_eq!(advance(Some(u64::MAX), &coverage).unwrap(), 25);
        assert_eq!(advance(Some(9), &coverage).unwrap(), 25);
        assert!(advance(Some(10), &coverage).is_err());
        assert!(advance(Some(25), &coverage).is_err());
        let outside = check(10).unwrap_err().to_string();
        assert!(
            outside.contains(
                "1/8 intervals outside, first program 0 dispatch 0 Mme rank 0 ticks 10..11"
            ),
            "{outside}"
        );
        assert!(
            check(26)
                .unwrap_err()
                .to_string()
                .contains("8/8 intervals outside")
        );
        assert!(
            checked_coverage(9, 25, &parsed)
                .unwrap_err()
                .to_string()
                .contains("ticks 24..25")
        );
        state
            .shared
            .release_command_slot(first, pages, slot_id)
            .unwrap();
        assert_eq!(state.shared.free_command_pages(), free);
        assert!(plan.validate(&state).is_err());
        state
            .shared
            .commit_command_slot(first, pages, slot_id + 1)
            .unwrap();
        assert!(plan.validate(&state).is_err());
        state.reset_programs().unwrap();
        assert!(plan.validate(&state).is_err());
    }

    #[test]
    fn driver_clock_rollover_and_torn_samples() {
        use crate::scal::TimeSync;
        let a = TimeSync {
            device_time: u64::MAX - 1000,
            host_time: 1,
            ..Default::default()
        };
        let mut b = TimeSync {
            device_time: 3999,
            host_time: 100001,
            ..Default::default()
        };
        Bracket::new(&a, &b).unwrap();
        b.device_time += 1 << 32;
        assert!(Bracket::new(&a, &b).is_err());
        b.device_time = a.device_time;
        assert!(Bracket::new(&a, &b).is_err());
        b.device_time -= 1;
        assert!(Bracket::new(&a, &b).is_err());
        b.device_time = 3999;
        b.host_time = 0;
        assert!(Bracket::new(&a, &b).is_err());
    }
}
