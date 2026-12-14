// SPDX-License-Identifier: MIT OR Apache-2.0
//! Do not release a device context while a posted command can still write
//! a queue, a DCCM marker or another owner's future Sync Manager slot.
use super::{Result, WAIT};
use std::{
    io::Write,
    sync::atomic::{Ordering, fence},
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Outcome {
    Complete,
    Refused,
    Unproven,
}

struct Pending<F: Fn() -> Outcome> {
    label: &'static str,
    sample: F,
    armed: bool,
}

impl<F: Fn() -> Outcome> Pending<F> {
    fn settle(&mut self) -> Result<()> {
        let start = Instant::now();
        let mut late = false;
        while self.armed {
            let outcome = (self.sample)();
            if outcome != Outcome::Unproven {
                self.armed = false;
                fence(Ordering::SeqCst);
                if late || outcome == Outcome::Refused {
                    return Err(format!("{} {outcome:?}, late={late}", self.label).into());
                }
                break;
            }
            if start.elapsed() >= WAIT {
                if !late {
                    let _ = writeln!(
                        std::io::stderr().lock(),
                        "{} has no retirement proof. Retaining lease and mappings.",
                        self.label
                    );
                    late = true;
                }
                std::thread::sleep(Duration::from_millis(2));
            } else {
                std::hint::spin_loop();
            }
        }
        Ok(())
    }
}

impl<F: Fn() -> Outcome> Drop for Pending<F> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.settle();
        }
    }
}

/// Every fallible admission check must precede this call. The sample must
/// be repeatable and free of writes, allocation and caller callbacks.
pub(super) fn publish(
    label: &'static str,
    doorbell: impl FnOnce(),
    sample: impl Fn() -> Outcome,
) -> Result<()> {
    let mut pending = Pending {
        label,
        sample,
        armed: true,
    };
    doorbell();
    pending.settle()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::Cell, panic::AssertUnwindSafe};

    #[test]
    fn ambiguous_receipt_keeps_guard_through_doorbell_unwind() {
        for unwind in [false, true] {
            for terminal in [Outcome::Complete, Outcome::Refused] {
                let polls = Cell::new(0);
                let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
                    publish(
                        "test",
                        || assert!(!unwind, "simulated failure after doorbell"),
                        || {
                            polls.set(polls.get() + 1);
                            if polls.get() == 4 {
                                terminal
                            } else {
                                Outcome::Unproven
                            }
                        },
                    )
                }));
                assert_eq!(polls.get(), 4);
                assert_eq!(r.is_err(), unwind);
                if let Ok(done) = r {
                    assert_eq!(done.is_ok(), terminal == Outcome::Complete);
                }
            }
        }
    }
}
