// SPDX-License-Identifier: MIT OR Apache-2.0
//! One checked, ungated copy per worker per generation. A DCCM ACK or
//! elapsed deadline alone can never release HBM after an arm publication.
use super::{Resources, Result, WAIT, engine::Engine, n, post::Outcome, wire};
use crate::collective::{Arm, Snapshot};
use std::{
    io::Write,
    sync::atomic::{Ordering, fence},
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Receipt {
    ctrl: n::Ctrl,
    status: n::CopyCtrl,
    lease: n::CopyLease,
}

impl Receipt {
    fn read(e: &Engine) -> Self {
        Self {
            ctrl: wire::engine(&e.map),
            status: wire::status(&e.map),
            lease: wire::lease(&e.map),
        }
    }
}

// The other two ranks can advance during this snapshot. Each can be
// only one pulse ahead of the last group drain. No other producer owns
// a counter during the three-arm retirement interval.
fn private_receipt(seen: [u32; 8], rank: usize, seq: u32) -> Option<u32> {
    if rank >= 3 || !(1..=n::MAX_PULSES).contains(&seq) {
        return None;
    }
    for (i, raw) in seen.into_iter().enumerate() {
        if (2..5).contains(&i) {
            if !(seq - 1..=seq).contains(&raw) {
                return None;
            }
        } else if raw != 0 {
            return None;
        }
    }
    Some(seen[rank + 2])
}

fn confirm(prior: Receipt, mut a: Receipt, raw: u32, mut b: Receipt) -> Outcome {
    use Outcome::*;
    a.ctrl.heartbeat = prior.ctrl.heartbeat;
    b.ctrl.heartbeat = prior.ctrl.heartbeat;
    let seq = prior.ctrl.staged;
    if a != b
        || seq == 0
        || seq > n::MAX_PULSES
        || prior.status.complete != seq - 1
        || prior.status.pulses != seq - 1
        || prior.ctrl.state != n::STAGED
    {
        return Unproven;
    }
    let mut expected = prior;
    expected.status.arm = seq;
    // execute.h latches issued immediately after engine_issue. Its
    // return-zero path cannot write CQ_CTL. Only an unchanged prior
    // generation with an exact pre-issue fault can prove refusal.
    if matches!(a.ctrl.fault, 4 | 5 | 7 | 12) {
        expected.ctrl.fault = a.ctrl.fault;
        expected.ctrl.state = n::FAULT;
        if a == expected && raw == seq - 1 {
            return Refused;
        }
    } else {
        expected.status.issued = seq;
        expected.status.observed = seq;
        expected.status.pulses = seq;
        expected.status.complete = seq;
        if a == expected && raw == seq {
            return Complete;
        }
    }
    Unproven
}

struct Pending<'a> {
    engine: &'a Engine,
    sync: &'a Resources,
    prior: Receipt,
    armed: bool,
}

impl Pending<'_> {
    fn settle(&mut self) -> Result<()> {
        let start = Instant::now();
        let mut late = false;
        while self.armed {
            let a = Receipt::read(self.engine);
            let seen = self.sync.all_counters();
            let again = self.sync.all_counters();
            let b = Receipt::read(self.engine);
            let rank = self.engine.index;
            let seq = self.prior.ctrl.staged;
            let outcome = private_receipt(seen, rank, seq)
                .filter(|&v| {
                    private_receipt(again, rank, seq) == Some(v)
                        && seen.iter().zip(again).all(|(&x, y)| x <= y)
                })
                .map_or(Outcome::Unproven, |raw| confirm(self.prior, a, raw, b));
            if outcome != Outcome::Unproven {
                self.armed = false;
                fence(Ordering::SeqCst);
                if late || outcome == Outcome::Refused {
                    return Err(format!("network eDMA late or refused {b:x?}").into());
                }
                break;
            }
            if start.elapsed() >= WAIT {
                if !late {
                    let _ = writeln!(
                        std::io::stderr(),
                        "network eDMA retirement unproven, retaining all mappings. SM2 {seen:x?}, {b:x?}"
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
impl Drop for Pending<'_> {
    fn drop(&mut self) {
        let _ = self.settle();
    }
}

pub(super) fn execute(
    engines: &[Engine],
    sync: &Resources,
    before: &[Snapshot],
    arms: &[Arm],
    seq: u32,
) -> Result<()> {
    if engines.len() != 3
        || arms.len() != 3
        || before.len() != 3
        || !(1..=n::MAX_PULSES).contains(&seq)
    {
        return Err("expected three network eDMA arms".into());
    }
    let mut pending = Vec::with_capacity(3);
    for ((e, snapshot), arm) in engines.iter().zip(before).zip(arms) {
        let p = snapshot.proof.ok_or("missing physical lease")?;
        if arm.generation != seq
            || snapshot.after.staged != seq
            || arm.arc != e.owner.arc
            || p.lease.magic != n::LOCAL_MAGIC
            || arm.local_tail.is_none()
            || e.lease != Some(p.lease)
            || snapshot.record.kind != n::COPY
            || p.status.pulses != seq - 1
            || p.status.complete != seq - 1
            || p.raw != seq - 1
        {
            return Err("unproven network eDMA generation".into());
        }
        pending.push(Pending {
            engine: e,
            sync,
            armed: false,
            prior: Receipt {
                ctrl: snapshot.after,
                status: p.status,
                lease: p.lease,
            },
        });
    }
    // No fallible operation between the first doorbell and the last.
    // The individual drop guards cover every partial exit and unwind.
    for p in &mut pending {
        p.armed = true;
        p.engine.map.publish(n::COPY_CTRL, seq);
    }
    for p in &mut pending {
        p.settle()?;
    }
    for (engine, arm) in engines.iter().zip(arms) {
        let readback = engine.map.read::<17>(0x3e00);
        if readback[..12] != arm.program
            || Some(&readback[12..16]) != arm.local_tail.as_ref().map(|v| v.as_slice())
            || readback[16] != seq
        {
            return Err(format!("network eDMA {} QMAN program changed", arm.arc).into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn supports_in_flight_rank_skew_and_rejects_foreign_signals() {
        for seq in [1, 2, n::MAX_PULSES] {
            for mask in 0..8 {
                let mut seen = [0; 8];
                for i in 0..3 {
                    seen[i + 2] = seq - 1 + ((mask >> i) & 1);
                }
                for rank in 0..3 {
                    assert_eq!(private_receipt(seen, rank, seq), Some(seen[rank + 2]));
                    for pos in 0..8 {
                        for value in [seq + 1, u32::MAX, (seq - 1).wrapping_sub(1)] {
                            let mut bad = seen;
                            bad[pos] = value;
                            if value != 0 || (2..5).contains(&pos) {
                                assert_eq!(private_receipt(bad, rank, seq), None);
                            }
                        }
                    }
                }
                assert_eq!(private_receipt(seen, 3, seq), None);
            }
        }
        assert_eq!(private_receipt([0; 8], 0, 0), None);
    }

    #[test]
    fn raw_and_two_exact_generations_required_on_completion_or_refusal() {
        use Outcome::*;
        let pre = Receipt {
            ctrl: n::Ctrl {
                staged: 9,
                state: n::STAGED,
                ack: 8,
                ..Default::default()
            },
            status: n::CopyCtrl {
                arm: 8,
                complete: 8,
                issued: 8,
                pulses: 8,
                observed: 8,
                proof: 0xfc50_0808,
                ..Default::default()
            },
            lease: n::CopyLease {
                first: 0xfc50_0808,
                ..Default::default()
            },
        };
        let mut done = pre;
        done.status.arm = 9;
        done.status.issued = 9;
        done.status.observed = 9;
        done.status.pulses = 9;
        done.status.complete = 9;
        let mut bad = pre;
        bad.ctrl.fault = 12;
        bad.ctrl.state = n::FAULT;
        bad.status.arm = 9;
        for (terminal, raw, outcome) in [(done, 9, Complete), (bad, 8, Refused)] {
            let mut b = terminal;
            b.ctrl.heartbeat = 0xdead_beef;
            assert_eq!(confirm(pre, terminal, raw, b), outcome);
            assert_eq!(confirm(pre, pre, raw, b), Unproven);
            for bit in 0..32 {
                assert_eq!(confirm(pre, terminal, raw ^ (1 << bit), b), Unproven);
            }
            for f in 0..7 {
                let mut t = terminal;
                match f {
                    0 => t.ctrl.ecr = 1,
                    1 => t.status.issued ^= 1,
                    2 => t.status.complete ^= 1,
                    3 => t.lease.cookie ^= 1,
                    4 => t.ctrl.staged ^= 1,
                    5 => t.status.proof ^= 4,
                    _ => t.status.reserved[9] = 1,
                }
                assert_eq!(confirm(pre, t, raw, t), Unproven);
            }
        }
        assert_eq!(confirm(pre, bad, 9, bad), Unproven);
    }
}
