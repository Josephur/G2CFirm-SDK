// SPDX-License-Identifier: MIT OR Apache-2.0
//! Optional G2R1 transfers. A single owner holds both control mappings and
//! the private guarded range until both writes and the RX have drained.
use super::*;
use g2cf_proto::mme_indirect::report::{self, PAIR_BYTES};
use std::fmt;

pub(in crate::runtime) const GUARD: usize = report::ALIGN as usize;
pub(in crate::runtime) const GUARDED: usize = PAIR_BYTES + 2 * GUARD;
const POISON: u8 = 0x9b;

/// Wait for a report this long unless the caller sets another limit.
pub const MME_REPORT_LIMIT: Duration = Duration::from_secs(2);

/// An MME engine did not acknowledge a completion report within the limit of
/// [`DagSession::set_mme_report_limit`].
///
/// The engine can still write the report into the memory of the session, so
/// the session sends nothing more to the card. It refuses all further work.
/// Ask [`DagSession::pending_mme_report`] whether the report arrived later. If
/// it did, close the session as usual. The results of the program that was
/// running are not verified.
///
/// If the report is still missing when the session is closed or dropped, the
/// session is not taken down: the card stays open, and the mappings and all
/// memory of the session stay in place until the process ends. The SDK does
/// not reset the card.
///
/// Find it with `error.downcast_ref::<MmeReportPending>()`.
///
/// [`DagSession::set_mme_report_limit`]: crate::runtime::dag::DagSession::set_mme_report_limit
/// [`DagSession::pending_mme_report`]: crate::runtime::dag::DagSession::pending_mme_report
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MmeReportPending {
    request: u32,
    engines: [bool; 2],
    waited: Duration,
    also: Option<String>,
}

impl MmeReportPending {
    /// Number of the request.
    pub fn request(&self) -> u32 {
        self.request
    }

    /// Which engines have not answered, ARC 31 first. At least one is `true`.
    pub fn engines(&self) -> [bool; 2] {
        self.engines
    }

    /// Time since the request.
    pub fn waited(&self) -> Duration {
        self.waited
    }
}

impl fmt::Display for MmeReportPending {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let arcs = match self.engines {
            [true, false] => "ARC 31",
            [false, true] => "ARC 32",
            _ => "ARC 31 and ARC 32",
        };
        write!(
            f,
            "MME report {} is still missing from {arcs} after {:?}. Do not use the card again before it arrives",
            self.request, self.waited
        )?;
        match &self.also {
            Some(e) => write!(f, ". Before that: {e}"),
            None => Ok(()),
        }
    }
}

impl std::error::Error for MmeReportPending {}

/// A request that at least one engine has not acknowledged.
struct Owed {
    seq: u32,
    since: Instant,
    also: Option<String>,
}

pub(super) struct Reporter {
    area: Span,
    last: u32,
    limit: Duration,
    owed: Option<Owed>,
    enabled: bool,
    // Qualification only. Compare every record against a second acquisition.
    audit: bool,
}

/// Two intact records. The text says what is wrong with their contents.
type Records = (Cores, Option<String>);

fn checked_records(bytes: &[u8], seq: u32) -> Result<Records> {
    if bytes.len() != GUARDED
        || bytes[..GUARD] != [POISON; GUARD]
        || bytes[GUARD + PAIR_BYTES..] != [POISON; GUARD]
    {
        return Err("MME report guard or length mismatch".into());
    }
    let text = |e| format!("invalid MME report pair for request {seq}, fault {e}");
    let cores = report::read_pair(&bytes[GUARD..GUARD + PAIR_BYTES], seq).map_err(text)?;
    Ok((cores, report::validate_pair(&cores).err().map(text)))
}

pub(super) fn compare(cores: Cores, serial: Cores) -> Result<()> {
    for (mut c, reference) in cores.into_iter().zip(serial) {
        // The live heartbeat continues advancing between the two snapshots.
        c.heartbeat = reference.heartbeat;
        if c != reference {
            return Err(format!(
                "MME report disagrees with serial snapshot: {c:#x?} vs {reference:#x?}"
            )
            .into());
        }
    }
    Ok(())
}

fn end_sequence(last: u32, counts: impl IntoIterator<Item = usize>) -> Result<u32> {
    counts.into_iter().try_fold(last, |seq, windows| {
        let count = u32::try_from(windows)?;
        seq.checked_add(count)
            .filter(|&end| end < report::ERROR)
            .ok_or_else(|| "MME report sequence exhausted".into())
    })
}

fn answered(ack: u32, seq: u32) -> bool {
    ack == seq || ack == (seq | report::ERROR)
}

/// Poll one engine. `None` means that a read after the limit found no answer.
/// The host can stop for any time between a read and the clock, so an earlier
/// read proves nothing.
fn wait_ack(
    start: Instant,
    limit: Duration,
    seq: u32,
    mut read: impl FnMut() -> u32,
) -> Option<u32> {
    let mut last = false;
    loop {
        let ack = read();
        if answered(ack, seq) {
            return Some(ack);
        }
        if last {
            return None;
        }
        let waited = start.elapsed();
        last = waited >= limit;
        // An answer usually takes microseconds. Leave the CPU to others
        // when it does not.
        if !last && waited >= Duration::from_millis(10) {
            std::thread::sleep(Duration::from_micros(100).min(limit - waited));
        }
    }
}

impl Reporter {
    fn base(&self) -> u64 {
        self.area.address() + GUARD as u64
    }

    fn check_ports(&self, pair: &Pair, installed: bool) -> Result<()> {
        for i in 0..2 {
            let p = pair.arc(i)?.report_port();
            p.validate_idle(self.base(), installed, self.last)
                .map_err(|e| {
                    format!(
                        "ARC {} G2R1 refused, fault {e}, base={:#x}, port={p:#x?}",
                        31 + i,
                        self.base()
                    )
                })?;
        }
        Ok(())
    }
}

impl Pair {
    // Called exclusively by the G2R1-pinned, resident Compact owner.
    // Read the boot ports without writing the destination or request.
    pub(in crate::runtime) fn probe_reports(&mut self, area: Span) -> Result<()> {
        if self.reporter.is_some()
            || self.layout != MmeLayout::Compact
            || self.boot.iter().any(|c| {
                !matches!(
                    c.caps & !LATER_CAPS,
                    REPORT_CAPS | PROFILE_CAPS | SRAM_B_CAPS
                )
            })
            || area.bytes() != GUARDED as u64
        {
            return Err("MME reports require fresh G2R1 ports on both Compact ARCs".into());
        }
        self.probe_profiles()?;
        let reporter = Reporter {
            area,
            last: 0,
            limit: MME_REPORT_LIMIT,
            owed: None,
            enabled: false,
            audit: false,
        };
        reporter.check_ports(self, false)?;
        self.reporter = Some(reporter);
        Ok(())
    }

    pub(in crate::runtime) fn reports_enabled(&self) -> bool {
        self.reporter.as_ref().is_some_and(|r| r.enabled)
    }

    // Reject the entire sequence before any upload or compute publication.
    // Repeats consume new IDs. The setup/reset path always uses serial MMIO.
    pub(in crate::runtime) fn check_report_capacity(
        &self,
        counts: impl Iterator<Item = usize>,
    ) -> Result<()> {
        if let Some(r) = self.reporter.as_ref().filter(|r| r.enabled) {
            end_sequence(r.last, counts)?;
        }
        Ok(())
    }

    pub(in crate::runtime) fn can_enable_reports(&self) -> Result<()> {
        if self.reporter.is_none() {
            return Err("open the session with the G2R1 image to request MME reports".into());
        }
        // Only window-boundary parallel MMIO conflicts with G2R1 window
        // reports. Setup-only parallel MMIO finishes synchronously before
        // publication and never touches the report window path.
        if self.parallel_window {
            return Err("disable parallel MME readback first".into());
        }
        Ok(())
    }

    pub(in crate::runtime) fn configure_reports(
        &mut self,
        s: &mut Session,
        enabled: bool,
        audit: bool,
    ) -> Result<()> {
        if !enabled {
            if let Some(r) = self.reporter.as_mut() {
                r.enabled = false;
                r.audit = false;
            }
            return Ok(());
        }
        self.can_enable_reports()?;
        let r = self.reporter.as_ref().ok_or("missing MME report ports")?;
        r.check_ports(self, r.last != 0)?;
        if r.last == 0 {
            self.read()?;
            let initial = [POISON; GUARDED];
            s.upload(r.area, &initial)?;
            if s.download(r.area)? != initial {
                return Err("MME report storage preflight failed".into());
            }
            for i in 0..2 {
                self.arc(i)?.install_report_destination(r.base());
            }
            r.check_ports(self, true)?;
            // First request is always checked independently over MMIO.
            let mut ignored = Duration::ZERO;
            let (probe, wrong) =
                self.fetch_reports(s, None, &mut ignored, |_| Ok(Duration::ZERO))?;
            if let Some(text) = wrong {
                return Err(text.into());
            }
            compare(probe, self.read()?)?;
        }
        let r = self.reporter.as_mut().ok_or("missing report owner")?;
        r.enabled = true;
        r.audit = audit;
        Ok(())
    }

    /// Longest wait for both engines.
    pub(in crate::runtime) fn set_report_limit(&mut self, limit: Duration) -> Result<()> {
        self.reporter
            .as_mut()
            .ok_or("open the session with the G2R1 image to request MME reports")?
            .limit = limit;
        Ok(())
    }

    /// Requests left before the numbers of this session run out.
    pub(in crate::runtime) fn reports_left(&self) -> Option<u32> {
        self.reporter.as_ref().map(|r| report::ERROR - 1 - r.last)
    }

    /// The missing report, unless both engines have answered by now. Until
    /// then nothing else may be sent to the engines.
    pub(in crate::runtime) fn poll_owed(&mut self) -> Option<MmeReportPending> {
        let owed = self.reporter.as_ref()?.owed.as_ref()?;
        let engines = [0, 1].map(|i| {
            !self
                .arc(i)
                .is_ok_and(|arc| answered(arc.report_ack(), owed.seq))
        });
        if engines != [false; 2] {
            return Some(MmeReportPending {
                request: owed.seq,
                engines,
                waited: owed.since.elapsed(),
                also: owed.also.clone(),
            });
        }
        let seq = owed.seq;
        let r = self.reporter.as_mut()?;
        r.last = seq;
        r.owed = None;
        None
    }

    /// Refuse every host write to the engines while they owe a report.
    pub(super) fn check_owed(&mut self) -> Result<()> {
        self.poll_owed().map_or(Ok(()), |e| Err(e.into()))
    }

    /// Request both records and wait until neither engine can write any more.
    /// `check` runs meanwhile. Return the request and the time of `check`.
    fn request_records(
        &mut self,
        check: impl FnOnce() -> Result<Duration>,
    ) -> Result<(u32, Duration)> {
        self.check_owed()?;
        let r = self.reporter.as_ref().ok_or("missing MME report owner")?;
        let seq = end_sequence(r.last, [1])?;
        let limit = r.limit;
        // Acquire both before publishing either request. An error on one
        // engine must never cause the other mapping to be released early.
        let arcs = [self.arc(0)?, self.arc(1)?];
        for arc in &arcs {
            arc.request_report(seq);
        }
        let since = Instant::now();
        // Defer even a failed SOB check until both writers drain.
        // No subsequent transfer is submitted after a failed check.
        let checked = check();
        let start = Instant::now();
        let acks = [0, 1].map(|i| wait_ack(start, limit, seq, || arcs[i].report_ack()));
        let [Some(a), Some(b)] = acks else {
            drop(arcs);
            let error = MmeReportPending {
                request: seq,
                engines: acks.map(|a| a.is_none()),
                waited: since.elapsed(),
                also: checked.err().map(|e| e.to_string()),
            };
            self.reporter
                .as_mut()
                .ok_or("missing MME report owner")?
                .owed = Some(Owed {
                seq,
                since,
                also: error.also.clone(),
            });
            return Err(error.into());
        };
        for (arc, ack) in arcs.iter().zip([a, b]) {
            if ack != seq || arc.report_status() != 0 {
                return Err(format!(
                    "refused MME report {seq}: {:#x?} {:#x?}",
                    arc.report_port(),
                    arc.snapshot()?
                )
                .into());
            }
        }
        drop(arcs);
        self.reporter
            .as_mut()
            .ok_or("missing MME report owner")?
            .last = seq;
        Ok((seq, checked?))
    }

    fn fetch_reports(
        &mut self,
        s: &mut Session,
        start: Option<Instant>,
        elapsed: &mut Duration,
        check_sobs: impl FnOnce(&Session) -> Result<Duration>,
    ) -> Result<Records> {
        let area = self
            .reporter
            .as_ref()
            .ok_or("missing MME report owner")?
            .area;
        let (seq, spent) = self.request_records(|| check_sobs(s))?;
        s.consume_download(area, |bytes| {
            if let Some(start) = start {
                *elapsed += start.elapsed() - spent;
            }
            checked_records(bytes, seq)
        })
    }

    pub(super) fn report_boundary(
        &mut self,
        s: &mut Session,
        start: Option<Instant>,
        elapsed: &mut Duration,
        check_sobs: impl FnOnce(&Session) -> Result<Duration>,
    ) -> Result<Cores> {
        let (cores, wrong) = self.fetch_reports(s, start, elapsed, check_sobs)?;
        if let Some(text) = wrong {
            return Err(self.classify(cores, text.into()));
        }
        self.check_drained(cores)?;
        if self
            .reporter
            .as_ref()
            .ok_or("missing MME report owner")?
            .audit
        {
            compare(cores, self.read()?)?;
        }
        Ok(cores)
    }
    #[cfg(test)]
    pub(super) fn install_test_reporter(&mut self, area: Span) {
        self.reporter = Some(Reporter {
            area,
            last: 0,
            limit: MME_REPORT_LIMIT,
            owed: None,
            enabled: false,
            audit: false,
        });
    }

    #[cfg(test)]
    pub(super) fn set_test_reports_enabled(&mut self, enabled: bool) {
        if let Some(r) = self.reporter.as_mut() {
            r.enabled = enabled;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_exclude_wrap_and_error_bit() {
        assert_eq!(end_sequence(0, [1]).unwrap(), 1);
        assert_eq!(
            end_sequence(report::ERROR - 2, [1]).unwrap(),
            report::ERROR - 1
        );
        let last = report::ERROR - 29;
        assert_eq!(end_sequence(last, [14, 13, 1]).unwrap(), report::ERROR - 1);
        assert!(end_sequence(last, [14, 13, 1, 1]).is_err());
        assert!(end_sequence(1, [usize::MAX]).is_err());
        for last in [report::ERROR - 1, report::ERROR, u32::MAX] {
            assert!(end_sequence(last, [1]).is_err());
        }
    }

    /// Two engines backed by a file. `answer` plays the firmware of one.
    struct Engines(std::fs::File);

    impl Engines {
        fn open() -> (Self, Pair) {
            let (file, mut pair) = super::super::tests::memfd_pair(CAP_ALL | report::CAP_REPORTS);
            let area = crate::arena::Arena::hbm(0x1001_6000_5000_1780, GUARDED as u64)
                .unwrap()
                .backing();
            pair.install_test_reporter(area);
            (Self(file), pair)
        }

        fn at(engine: u64, word: u64) -> u64 {
            let stride = u64::from(g2cf_proto::arc_engine::ENGINE_ARC_DCCM_SIZE);
            4096 + engine * stride + u64::from(report::DCCM_OFF) + word
        }

        fn requested(&self, engine: u64) -> u32 {
            use std::os::unix::fs::FileExt;
            let mut word = [0; 4];
            self.0
                .read_exact_at(&mut word, Self::at(engine, 8))
                .unwrap();
            u32::from_le_bytes(word)
        }

        fn answer(&self, engine: u64, ack: u32) {
            use std::os::unix::fs::FileExt;
            self.0
                .write_all_at(&ack.to_le_bytes(), Self::at(engine, 12))
                .unwrap();
        }
    }

    fn pending(error: Box<dyn std::error::Error>) -> MmeReportPending {
        error.downcast_ref::<MmeReportPending>().unwrap().clone()
    }

    #[test]
    fn a_missing_answer_ends_at_the_limit_and_blocks_the_engines() {
        let none = || Ok(Duration::ZERO);
        for silent in [[true, false], [false, true], [true, true]] {
            let (fw, mut pair) = Engines::open();
            let limit = Duration::from_millis(30);
            pair.set_report_limit(limit).unwrap();
            for (i, s) in silent.into_iter().enumerate() {
                if !s {
                    fw.answer(i as u64, 1);
                }
            }
            let start = Instant::now();
            let e = pending(pair.request_records(none).unwrap_err());
            assert!(start.elapsed() >= limit && e.waited() >= limit);
            assert_eq!((e.request(), e.engines()), (1, silent));
            // The number of the open request stays used, and no other host
            // write reaches the engines.
            assert!(pending(pair.request_records(none).unwrap_err()).waited() >= e.waited());
            pending(pair.restore_passthrough().unwrap_err());
            assert_eq!([0, 1].map(|i| fw.requested(i)), [1; 2]);
            assert_eq!(pair.active_config().cfg_seq, 0);
            assert_eq!(pair.poll_owed().unwrap().engines(), silent);
            // One engine answers later, then the other. Both are needed.
            for (i, s) in silent.into_iter().enumerate() {
                if s {
                    assert!(pair.poll_owed().is_some());
                    fw.answer(i as u64, 1);
                }
            }
            assert_eq!(pair.poll_owed(), None);
            pair.check_owed().unwrap();
            // The next request has the next number.
            fw.answer(0, 2);
            fw.answer(1, 2);
            assert_eq!(pair.request_records(none).unwrap(), (2, Duration::ZERO));
        }
    }

    #[test]
    fn an_answer_within_the_limit_is_accepted_and_a_late_refusal_ends_the_wait() {
        let (fw, mut pair) = Engines::open();
        assert_eq!(pair.reports_left(), Some(report::ERROR - 1));
        let spent = Duration::from_micros(7);
        std::thread::scope(|s| {
            s.spawn(|| {
                while fw.requested(1) != 1 {
                    std::thread::yield_now();
                }
                std::thread::sleep(Duration::from_millis(25));
                fw.answer(1, 1);
                fw.answer(0, 1);
            });
            assert_eq!(pair.request_records(|| Ok(spent)).unwrap(), (1, spent));
        });
        assert_eq!(pair.reports_left(), Some(report::ERROR - 2));
        // A limit of zero still reads both answers.
        pair.set_report_limit(Duration::ZERO).unwrap();
        let e = pending(pair.request_records(|| Err("counter".into())).unwrap_err());
        assert_eq!(e.engines(), [true; 2]);
        assert!(e.to_string().ends_with("Before that: counter"), "{e}");
        assert!(pair.poll_owed().unwrap().to_string().contains("counter"));
        // A refusal is an answer too: the engine has stopped writing.
        fw.answer(0, 2);
        fw.answer(1, 2 | report::ERROR);
        assert_eq!(pair.poll_owed(), None);
        // A refusal in time is an ordinary error, not a missing answer.
        fw.answer(0, 3 | report::ERROR);
        fw.answer(1, 3);
        let e = pair.request_records(|| Ok(spent)).unwrap_err();
        assert!(e.to_string().starts_with("refused MME report 3"));
        assert!(!e.is::<MmeReportPending>());
        assert_eq!(pair.poll_owed(), None);
    }

    #[test]
    fn a_pause_of_the_host_does_not_lose_an_answer() {
        // The answer comes after read `after`. The host stops for `pause`
        // between that read and the clock.
        let wait = |limit, after, pause| {
            let mut reads = 0;
            let ack = wait_ack(Instant::now(), limit, 7, || {
                reads += 1;
                if reads == after {
                    std::thread::sleep(pause);
                }
                if reads > after { 7 } else { 6 }
            });
            (ack, reads)
        };
        let ms = Duration::from_millis;
        // The second engine starts after the first has used up the limit.
        assert_eq!(wait(Duration::ZERO, 1, Duration::ZERO), (Some(7), 2));
        assert_eq!(wait(ms(5), 1, ms(20)), (Some(7), 2));
        // Exactly one read follows the limit.
        assert_eq!(wait(Duration::ZERO, 2, Duration::ZERO), (None, 2));
        assert_eq!(wait(ms(5), 1, Duration::ZERO), (Some(7), 2));
    }

    #[test]
    fn reports_need_their_image() {
        let (_file, mut pair) = super::super::tests::memfd_pair(CAP_ALL);
        assert!(pair.set_report_limit(Duration::MAX).is_err());
        assert_eq!(pair.reports_left(), None);
        assert_eq!(pair.poll_owed(), None);
    }

    #[test]
    fn both_guards_are_required_for_valid_records() {
        let mut data = [POISON; GUARDED];
        for i in 0..2 {
            let c = G2cfMmeCtrlV1 {
                magic: G2CF_MME_MAGIC,
                abi_version: G2CF_MME_ABI_VERSION,
                caps: CAP_ALL | report::CAP_REPORTS,
                state: STATE_RUN,
                arc_num: 31 + i,
                engine_index: i,
                ..Default::default()
            }
            .to_le_bytes();
            let start = GUARD + i as usize * 256;
            let raw = &mut data[start..start + 256];
            raw[..128].copy_from_slice(&c);
            for j in 0..32 {
                let value = match j {
                    0 => 1,
                    1 => !1,
                    _ => g2cf_proto::read_u32_le(&c, j * 4) ^ 1,
                };
                g2cf_proto::write_u32_le(raw, 128 + 4 * j, value);
            }
        }
        assert_eq!(checked_records(&data, 1).unwrap().1, None);
        assert!(checked_records(&data[..GUARDED - 1], 1).is_err());
        // An intact record of a refused word keeps its contents.
        let mut faulted = data;
        for (off, mask) in [(0x1c, 0), (128 + 0x1c, 1)] {
            g2cf_proto::write_u32_le(&mut faulted[GUARD + off..], 0, FAULT_TABLE_OOB ^ mask);
        }
        let (cores, text) = checked_records(&faulted, 1).unwrap();
        assert_eq!(cores.map(|c| c.fault_code), [FAULT_TABLE_OOB, 0]);
        let text = text.unwrap();
        assert_eq!(text, "invalid MME report pair for request 1, fault 4");
        faulted[GUARD + 0x1c] ^= 1;
        assert!(checked_records(&faulted, 1).is_err());
        for i in (0..GUARD).chain(GUARD + PAIR_BYTES..GUARDED) {
            data[i] ^= 1;
            assert!(checked_records(&data, 1).is_err());
            data[i] ^= 1;
        }
    }

    #[test]
    fn report_audit_ignores_only_heartbeat() {
        let serial = [G2cfMmeCtrlV1::default(); 2];
        for core in 0..2 {
            for word in 0..32 {
                let mut raw = [0; 128];
                raw[4 * word] = 1;
                let mut actual = serial;
                actual[core] = G2cfMmeCtrlV1::from_le_bytes(&raw).unwrap();
                assert_eq!(compare(actual, serial).is_ok(), word == 4);
            }
        }
    }
}
