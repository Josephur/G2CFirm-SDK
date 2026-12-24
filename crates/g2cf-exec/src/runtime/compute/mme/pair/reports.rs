// SPDX-License-Identifier: MIT OR Apache-2.0
//! Optional G2R1 transfers. A single owner holds both control mappings and
//! the private guarded range until both writes and the RX have drained.
use super::*;
use g2cf_proto::mme_indirect::report::{self, PAIR_BYTES};

pub(in crate::runtime) const GUARD: usize = report::ALIGN as usize;
pub(in crate::runtime) const GUARDED: usize = PAIR_BYTES + 2 * GUARD;
const POISON: u8 = 0x9b;

pub(super) struct Reporter {
    area: Span,
    last: u32,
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

    fn fetch_reports(
        &mut self,
        s: &mut Session,
        start: Option<Instant>,
        elapsed: &mut Duration,
        check_sobs: impl FnOnce(&Session) -> Result<Duration>,
    ) -> Result<Records> {
        let r = self.reporter.as_ref().ok_or("missing MME report owner")?;
        let seq = end_sequence(r.last, [1])?;
        let area = r.area;
        let checked;
        // Acquire both before publishing either request. An error on one
        // engine must never cause the other mapping to be released early.
        {
            let arcs = [self.arc(0)?, self.arc(1)?];
            for arc in &arcs {
                arc.request_report(seq);
            }
            let start = Instant::now();
            // Defer even a failed SOB check until both writers drain.
            // No subsequent transfer is submitted after a failed check.
            checked = check_sobs(s);
            let mut late = false;
            let mut acks = [0; 2];
            for (i, arc) in arcs.iter().enumerate() {
                loop {
                    let ack = arc.report_ack();
                    if ack == seq || ack == (seq | report::ERROR) {
                        acks[i] = ack;
                        break;
                    }
                    if start.elapsed() >= Duration::from_secs(2) {
                        if !late {
                            eprintln!(
                                "ARC {} report {seq} pending, ack={ack:#x}. Retaining mappings and lease.",
                                31 + i
                            );
                            late = true;
                        }
                        std::thread::sleep(Duration::from_millis(100));
                    }
                }
            }
            for (arc, ack) in arcs.iter().zip(acks) {
                if late || ack != seq || arc.report_status() != 0 {
                    return Err(format!(
                        "late or refused MME report {seq}: {:#x?} {:#x?}",
                        arc.report_port(),
                        arc.snapshot()?
                    )
                    .into());
                }
            }
        }
        self.reporter
            .as_mut()
            .ok_or("missing MME report owner")?
            .last = seq;
        let spent = checked?;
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
