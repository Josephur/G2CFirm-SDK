// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tell a route word refused by the firmware from every other failure.
//!
//! The first refused word latches a fault. The engine then completes every
//! later slot without work, so the program still drains. The next accepted
//! configuration clears the fault.
use super::*;
use std::fmt;

type BoxError = Box<dyn std::error::Error>;

/// Why an MME engine refused a route word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteFault {
    /// The word names a matrix past the end of the run's table.
    Matrix,
    /// The word asks for no rows, or for more than the run allows.
    Rows,
}

impl RouteFault {
    fn new(code: u32) -> Option<Self> {
        match code {
            FAULT_TABLE_OOB => Some(Self::Matrix),
            FAULT_BAD_BUCKET => Some(Self::Rows),
            _ => None,
        }
    }
}

/// A Compact program read a route word that the MME firmware refused, and
/// nothing else went wrong.
///
/// A session returns this only after checking all of the following. Any other
/// failure, above all of work that did not drain, keeps its own error.
///
/// - Everything submitted has drained.
/// - All eight completion counters have their expected values.
/// - Both MME engines accepted their configuration, passed every descriptor
///   and report no fault other than a refused word.
///
/// The results of the program are invalid. Products after the refused word
/// did not run, while the programs that depend on them did. As after any
/// error, the session is tainted: close it and open a new one.
///
/// Find it with `error.downcast_ref::<RouteRefusal>()`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteRefusal {
    engines: [Option<RouteFault>; 2],
    program: Option<usize>,
    window: usize,
    text: String,
}

impl RouteRefusal {
    /// What each MME engine refused, ARC 31 first. At least one is present.
    pub fn engines(&self) -> [Option<RouteFault>; 2] {
        self.engines
    }

    /// Position of the program in the slice given to the call, zero for a
    /// single program. `None` for flights, which are checked together.
    pub fn program(&self) -> Option<usize> {
        self.program
    }

    /// Completion window of the program whose check found the refusal.
    /// Streamed programs and flights are checked once, at the last window.
    pub fn window(&self) -> usize {
        self.window
    }

    /// Set the position within a sequence. Leaves other errors alone.
    pub(in crate::runtime) fn at(mut error: BoxError, program: usize) -> BoxError {
        if let Some(refusal) = error.downcast_mut::<Self>() {
            refusal.program = Some(program);
        }
        error
    }
}

impl fmt::Display for RouteRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

impl std::error::Error for RouteRefusal {}

/// Both control blocks are as configured except for a refused word. The
/// other conditions of [RouteRefusal] are still open.
#[derive(Debug)]
struct Refused {
    cores: Cores,
    text: String,
}

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

impl std::error::Error for Refused {}

/// What both engines must have counted at a drained boundary.
#[derive(Clone, Copy)]
pub(in crate::runtime) struct Passed {
    pub before: Cores,
    /// The table resets its cursor at the end.
    pub resets: bool,
    /// All descriptors since `before`, routed or not.
    pub slots: u32,
    pub program: Option<usize>,
    pub window: usize,
}

impl Passed {
    /// After a refusal, ordinary products in the table count as skipped. So
    /// only the sum of the three counters is known.
    fn check(&self, after: Cores) -> Result<()> {
        for (a, b) in self.before.iter().zip(after) {
            let cursor = if self.resets {
                Some(0)
            } else {
                a.wd_seq.checked_add(self.slots)
            };
            let passed = [
                (a.patched_count, b.patched_count),
                (a.skipped_count, b.skipped_count),
                (a.passthrough_count, b.passthrough_count),
            ]
            .iter()
            .fold(0u32, |n, (a, b)| n.wrapping_add(b.wrapping_sub(*a)));
            if Some(b.wd_seq) != cursor || passed != self.slots {
                return Err(format!("ARC {} did not pass every descriptor", b.arc_num).into());
            }
        }
        Ok(())
    }
}

impl Pair {
    /// Check control blocks read after a drain.
    pub(super) fn check_drained(&self, cores: Cores) -> Result<()> {
        check_pair(self.layout, cores, self.config, self.boot).map_err(|e| self.classify(cores, e))
    }

    /// Mark the error of a drained check if a refused word explains it alone.
    pub(super) fn classify(&self, cores: Cores, error: BoxError) -> BoxError {
        let routed = self.config.flags & CTRL_FLAG_COMPACT_BUCKETS != 0;
        let refused = cores
            .iter()
            .all(|c| c.fault_code == FAULT_NONE || RouteFault::new(c.fault_code).is_some());
        let rest = cores.map(|c| G2cfMmeCtrlV1 {
            fault_code: FAULT_NONE,
            ..c
        });
        if !routed || !refused || check_pair(self.layout, rest, self.config, self.boot).is_err() {
            return error;
        }
        let text = error.to_string();
        Refused { cores, text }.into()
    }

    /// Turn the error of a drained check into a [RouteRefusal] if every
    /// condition holds. `counters` reads all completion counters once more.
    /// Any other error keeps its text.
    pub(in crate::runtime) fn explain(
        &self,
        error: BoxError,
        passed: Option<Passed>,
        counters: impl FnOnce() -> Result<()>,
    ) -> BoxError {
        let refused = match error.downcast::<Refused>() {
            Ok(refused) => *refused,
            Err(error) => return error,
        };
        let confirmed = passed.filter(|p| {
            p.check(refused.cores)
                .and_then(|()| {
                    // Reports are copies. Ask the engines themselves.
                    let now = [self.arc(0)?.snapshot()?, self.arc(1)?.snapshot()?];
                    reports::compare(refused.cores, now)
                })
                .and_then(|()| counters())
                .is_ok()
        });
        match confirmed {
            Some(p) => RouteRefusal {
                engines: refused.cores.map(|c| RouteFault::new(c.fault_code)),
                program: p.program,
                window: p.window,
                text: refused.text,
            }
            .into(),
            None => refused.text.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::memfd_pair;
    use super::*;
    use g2cf_proto::arc_engine::ENGINE_ARC_DCCM_SIZE;
    use g2cf_proto::mme_indirect::G2CF_MME_CTRL_DCCM_OFF;
    use std::fs::File;
    use std::os::unix::fs::FileExt;

    const SLOTS: u32 = 128;

    fn store(file: &File, cores: Cores) {
        for (i, c) in cores.iter().enumerate() {
            let at = 4096
                + i as u64 * u64::from(ENGINE_ARC_DCCM_SIZE)
                + u64::from(G2CF_MME_CTRL_DCCM_OFF);
            file.write_all_at(&c.to_le_bytes(), at).unwrap();
        }
    }

    /// A pair with an active table, its state before and after a program
    /// whose 41st word was refused on both engines.
    fn refused() -> (File, Pair, Cores, Cores) {
        let (file, mut pair) = memfd_pair(CAP_ALL);
        // The host fields an accepted publication leaves on both engines.
        let table = 0x1001_6000_1000_0000u64;
        pair.config = G2cfMmeCtrlV1 {
            cfg_seq: 7,
            mode: MODE_BUCKET_V2,
            flags: CTRL_FLAG_COMPACT_BUCKETS,
            table_entries: 1,
            router_entries: SLOTS,
            table_hbm_addr_lo: table as u32,
            table_hbm_addr_hi: (table >> 32) as u32,
            router_hbm_off: 0x1000,
            ..Default::default()
        };
        let win = validate_ctrl_config(&pair.config).unwrap().unwrap();
        let before = pair.boot.map(|boot| {
            let mut raw = boot.to_le_bytes();
            raw[0x20..0x48].copy_from_slice(&pair.config.to_le_bytes()[0x20..0x48]);
            G2cfMmeCtrlV1 {
                ack_seq: 7,
                win_msb: win.win_msb,
                win_lsb: win.win_lsb,
                win_ofs: win.win_ofs,
                wd_seq: 256,
                patched_count: 200,
                skipped_count: 50,
                passthrough_count: u32::MAX,
                ..G2cfMmeCtrlV1::from_le_bytes(&raw).unwrap()
            }
        });
        store(&file, before);
        pair.read().unwrap();
        let after = before.map(|c| G2cfMmeCtrlV1 {
            fault_code: FAULT_TABLE_OOB,
            wd_seq: c.wd_seq + SLOTS,
            patched_count: c.patched_count + 38,
            skipped_count: c.skipped_count + 88,
            passthrough_count: 1,
            heartbeat: c.heartbeat + 5,
            ..c
        });
        store(&file, after);
        (file, pair, before, after)
    }

    fn passed(before: Cores) -> Passed {
        Passed {
            before,
            resets: false,
            slots: SLOTS,
            program: Some(0),
            window: 3,
        }
    }

    fn is_refusal(error: &BoxError) -> bool {
        error.downcast_ref::<RouteRefusal>().is_some()
    }

    #[test]
    fn a_drained_refusal_has_its_own_type_and_the_old_text() {
        let (file, pair, before, after) = refused();
        let old = check_pair(pair.layout, after, pair.config, pair.boot).unwrap_err();
        let error = pair.check_drained(after).unwrap_err();
        assert!(!is_refusal(&error));
        // The engines keep counting heartbeats until the second read.
        store(&file, after.map(|c| G2cfMmeCtrlV1 { heartbeat: 99, ..c }));
        let error = pair.explain(error, Some(passed(before)), || Ok(()));
        assert_eq!(error.to_string(), old.to_string());
        assert!(error.to_string().starts_with("MME negotiation fault 4: "));
        let error = RouteRefusal::at(error, 2);
        let refusal = error.downcast_ref::<RouteRefusal>().unwrap();
        assert_eq!(refusal.engines(), [Some(RouteFault::Matrix); 2]);
        assert_eq!((refusal.program(), refusal.window()), (Some(2), 3));

        // One engine is enough, and each has its own reason.
        let mut one = after;
        one[0].fault_code = FAULT_NONE;
        one[1].fault_code = FAULT_BAD_BUCKET;
        store(&file, one);
        let error = pair.check_drained(one).unwrap_err();
        let error = pair.explain(error, Some(passed(before)), || Ok(()));
        let refusal = error.downcast_ref::<RouteRefusal>().unwrap();
        assert_eq!(refusal.engines(), [None, Some(RouteFault::Rows)]);

        // A table that resets its cursor ends at zero.
        let reset = after.map(|c| G2cfMmeCtrlV1 { wd_seq: 0, ..c });
        store(&file, reset);
        for (resets, expected) in [(true, true), (false, false)] {
            let p = Passed {
                resets,
                ..passed(before)
            };
            let error = pair.check_drained(reset).unwrap_err();
            assert_eq!(
                is_refusal(&pair.explain(error, Some(p), || Ok(()))),
                expected
            );
        }
    }

    #[test]
    fn every_open_condition_keeps_the_plain_error() {
        let (file, pair, before, after) = refused();
        let text = pair.check_drained(after).unwrap_err().to_string();
        let plain = |passed, counters: Result<()>| {
            let error = pair.check_drained(after).unwrap_err();
            let error = pair.explain(error, passed, || counters);
            assert!(!is_refusal(&error));
            assert_eq!(error.to_string(), text);
        };
        // No table, a wrong counter, a missing descriptor.
        plain(None, Ok(()));
        plain(Some(passed(before)), Err("DAG SOBs".into()));
        for slots in [SLOTS - 1, SLOTS + 1] {
            let p = Passed {
                slots,
                ..passed(before)
            };
            plain(Some(p), Ok(()));
        }
        // An engine that moved on after its report.
        let mut moved = after;
        moved[1].skipped_count += 1;
        store(&file, moved);
        plain(Some(passed(before)), Ok(()));
        store(&file, after);

        // Any other difference on either engine.
        for i in 0..2 {
            for change in [
                |c: &mut G2cfMmeCtrlV1| c.fault_code = FAULT_BAD_MODE,
                |c: &mut G2cfMmeCtrlV1| c.fault_code = FAULT_BAD_ENTRY_ADDR,
                |c: &mut G2cfMmeCtrlV1| c.fault_code = FAULT_EXCEPTION,
                |c: &mut G2cfMmeCtrlV1| c.state = STATE_FAULT,
                |c: &mut G2cfMmeCtrlV1| c.ack_status = FAULT_TABLE_OOB,
                |c: &mut G2cfMmeCtrlV1| c.ack_seq += 1,
                |c: &mut G2cfMmeCtrlV1| c.mode = MODE_PASSTHROUGH,
                |c: &mut G2cfMmeCtrlV1| c.win_ofs += 1,
                |c: &mut G2cfMmeCtrlV1| c.wd_seq -= 1,
                |c: &mut G2cfMmeCtrlV1| c.patched_count -= 1,
            ] {
                let mut bad = after;
                change(&mut bad[i]);
                store(&file, bad);
                let old = check_pair(pair.layout, bad, pair.config, pair.boot).unwrap_err();
                let error = pair.check_drained(bad).unwrap_err();
                let error = pair.explain(error, Some(passed(before)), || Ok(()));
                assert!(!is_refusal(&error), "{error}");
                assert_eq!(error.to_string(), old.to_string());
            }
        }
    }

    #[test]
    fn only_a_drained_check_with_a_table_looks_for_refusals() {
        let (_file, mut pair, before, after) = refused();
        // Setup and restore read the same blocks and report plain text.
        for error in [pair.read().unwrap_err(), pair.read_setup().unwrap_err()] {
            let error = pair.explain(error, Some(passed(before)), || Ok(()));
            assert!(!is_refusal(&error));
        }
        // Without a table no route word was read.
        pair.config = G2cfMmeCtrlV1::default();
        let stock = pair.boot.map(|c| G2cfMmeCtrlV1 {
            fault_code: FAULT_TABLE_OOB,
            ..c
        });
        let error = pair.check_drained(stock).unwrap_err();
        assert!(error.downcast_ref::<Refused>().is_none());
        assert!(!pair.classify(stock, "report".into()).is::<Refused>());
        let other: BoxError = "timeout".into();
        let other = pair.explain(other, Some(passed(before)), || Ok(()));
        assert_eq!(RouteRefusal::at(other, 1).to_string(), "timeout");
        assert!(pair.check_drained(after).is_err());
    }
}
