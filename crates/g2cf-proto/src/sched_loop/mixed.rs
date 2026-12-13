// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in repeated jobs on the exclusive compute scheduler. No allocation,
//! no device access. The caller owns the exact named pools and all pages.
use super::{Step, stage};
use crate::{ProtoError, sched::SLOTS};

pub const CAP_MIXED: u32 = 16;
pub const MIXED: u32 = 0x3350_4f4c;
pub const AUDIT: u32 = 0x3344_5541;
pub const PAUSED: u32 = 4;
pub const TRACE_OFFSET: usize = 4608;
pub const WORKERS: usize = 26;
pub const QUEUE_BYTES: u32 = 2048;
pub const MME_BYTES: u32 = 52;
pub const TPC_BYTES: u32 = 16;
pub const CREDIT_BYTES: u32 = 1024;
pub const CREDIT_QUEUE: u32 = 0x4000;
pub const SESSION_STEPS: u32 = 8191;

/// All modes consume every hardware credit and verify the final idle queues.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CiPolicy {
    /// Additionally read each worker consumer index after every step.
    #[default]
    Each = 0,
    /// Use exact half-queue credits between physical boundary checks.
    Drain = 1,
}

/// Validate and snapshot the initial empty queues without pushing work.
/// Required before the first mixed job.
pub fn audit(seq: u32) -> Result<[u32; 64], ProtoError> {
    let mut w = stage(seq)?;
    w[0] = AUDIT;
    Ok(w)
}

/// A host-pinned epoch of one to 64 iterations. The first monitor signals
/// the eDMA ticket at 4 MME credits per step. The next signals receipt
/// at 24 TPC credits. Both payloads add one and use separate private SOBs.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mixed {
    pub step: Step,
    /// Absolute HBM address of the first checked 4 KiB MME command page.
    pub mme_page: u64,
    /// Zero for reuse, otherwise a multiple of 4096 bytes.
    pub mme_stride: u32,
    /// Region-5 page identifying the TPC list.
    pub tpc_ecb: u32,
    pub mme_sob: u32,
    pub tpc_sob: u32,
    pub receipt: u32,
    pub monitor: u32,
    /// Base and extent of the owner's region-5 HBM allocation.
    pub shared_base: u64,
    pub shared_bytes: u32,
    /// Global base of one short-SOB pool. The monitor pool is SM-local.
    pub sob_first: u32,
    pub sob_count: u32,
    pub mon_first: u32,
    pub mon_count: u32,
    /// Maximum steps per publication. Set to the limit for autonomous
    /// execution or one for a matched host-paced reference.
    pub quota: u32,
    pub ci_policy: CiPolicy,
}

impl Mixed {
    /// Encode with the same region-5 flag page that will be published in
    /// DCCM. Pass zero for the first cursor, then the exact PAUSED count.
    /// The firmware pins the whole plan through the terminal drain.
    pub fn encode(self, seq: u32, flag: u32, cursor: u32) -> Result<[u32; 64], ProtoError> {
        self.encode_pages(seq, flag, cursor, self.step.limit)
    }

    pub(super) fn encode_pages(
        self,
        seq: u32,
        flag: u32,
        cursor: u32,
        page_count: u32,
    ) -> Result<[u32; 64], ProtoError> {
        let mut w = self.step.encode(seq)?;
        let err = ProtoError::OutOfRange;
        let limit = self.step.limit;
        let base = self.shared_base as u32;
        if cursor >= limit
            || !(1..=limit).contains(&self.quota)
            || (0..limit).any(|n| self.step.payload + self.step.stride * n == self.step.stop)
            || !crate::mme_indirect::is_valid_user_hbm_va(self.shared_base)
            || self.shared_base >> 32 != self.mme_page >> 32
            || base & 0xf000_0fff != 0x5000_0000
            || self.shared_bytes == 0
            || self.shared_bytes > 0x6000_0000 - base
            || self.mme_stride >= self.shared_bytes
            || self.tpc_ecb == flag
            || (self.shared_bytes | self.mme_page as u32 | self.mme_stride | flag | self.tpc_ecb)
                & 4095
                != 0
        {
            return Err(err);
        }
        let pages = base..=base + self.shared_bytes - 4096;
        if !pages.contains(&self.tpc_ecb) || !pages.contains(&flag) {
            return Err(err);
        }
        let mut page = self.mme_page as u32;
        for _ in 0..page_count {
            if !pages.contains(&page) || page == flag || page == self.tpc_ecb {
                return Err(err);
            }
            page += self.mme_stride;
        }
        let ids = [
            self.step.gate,
            self.step.completion,
            self.mme_sob,
            self.tpc_sob,
            self.receipt,
        ];
        if self.sob_first >= 32768
            || self.sob_count > 8192 - (self.sob_first & 8191)
            || self.mon_first >= 2048
            || !(2..=2048 - self.mon_first).contains(&self.mon_count)
            || !(self.mon_first..=self.mon_first + self.mon_count - 2).contains(&self.monitor)
            || ids.iter().enumerate().any(|(i, id)| {
                !(self.sob_first..self.sob_first + self.sob_count).contains(id)
                    || ids[..i].contains(id)
            })
        {
            return Err(err);
        }
        w[0] = MIXED;
        w[12..29].copy_from_slice(&[
            self.mme_page as u32,
            (self.mme_page >> 32) as u32,
            self.mme_stride,
            self.tpc_ecb,
            self.mme_sob,
            self.tpc_sob,
            self.receipt,
            self.monitor,
            base,
            self.shared_bytes,
            self.sob_first,
            self.sob_count,
            self.mon_first,
            self.mon_count,
            self.quota,
            self.ci_policy as u32,
            cursor,
        ]);
        Ok(w)
    }
}

/// TIMER0 pairs cover the two ARM writes through the five observed SOB
/// targets. Unused stamp slots are unspecified. CI order is two MME cores,
/// then four DCOREs of six TPCs each, in physical order.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Trace {
    pub begin: [u32; SLOTS as usize],
    pub end: [u32; SLOTS as usize],
    pub ci: [u32; WORKERS],
    /// Cumulative completed bodies and scheduler-local hardware credit state.
    pub total: u32,
    pub mme_credits: u32,
    pub tpc_credits: u32,
    pub credit_ci: u32,
    pub steps: u32,
    pub seq: u32,
}

const _: () = {
    assert!(core::mem::size_of::<Trace>() == 640);
    assert!(core::mem::offset_of!(Trace, ci) == 512);
    assert!(core::mem::offset_of!(Trace, total) == 616);
    assert!(core::mem::offset_of!(Trace, seq) == 636);
    assert!(TRACE_OFFSET + core::mem::size_of::<Trace>() <= super::STAGE_OFFSET);
};

impl Trace {
    /// Cross-check every per-engine byte credit against the previous drain.
    pub fn check(
        &self,
        previous: &[u32; WORKERS],
        prior_total: u32,
        steps: u32,
        seq: u32,
    ) -> Result<(), ProtoError> {
        if seq == 0
            || seq != self.seq
            || steps != self.steps
            || steps > SLOTS
            || self.total > SESSION_STEPS
            || prior_total.checked_add(steps) != Some(self.total)
            || self.mme_credits != self.total * MME_BYTES / CREDIT_BYTES
            || self.tpc_credits != self.total * TPC_BYTES / CREDIT_BYTES
            || self.credit_ci != (self.mme_credits + self.tpc_credits) * 4 % QUEUE_BYTES
        {
            return Err(ProtoError::OutOfRange);
        }
        for (i, (&a, &b)) in previous.iter().zip(&self.ci).enumerate() {
            let delta = steps * if i < 2 { MME_BYTES } else { TPC_BYTES };
            if a >= QUEUE_BYTES || a & 3 != 0 || b != (a + delta) % QUEUE_BYTES {
                return Err(ProtoError::OutOfRange);
            }
        }
        let mut last = 0;
        for i in 0..steps as usize {
            let start = self.begin[i].wrapping_sub(self.begin[0]);
            let end = self.end[i].wrapping_sub(self.begin[0]);
            if (i > 0 && start <= last) || end <= start || end > 0x4000_0000 {
                return Err(ProtoError::OutOfRange);
            }
            last = end;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x1001_6001_5000_0000;
    const FLAG: u32 = BASE as u32;
    const ID: u32 = 2 * 8192 + 512;

    fn plan() -> Mixed {
        Mixed {
            step: Step {
                limit: 64,
                head: 61,
                gate: ID + 2,
                completion: ID + 3,
                initial: 3,
                delta: 2,
                stop: 0,
                payload: 128,
                stride: 4,
                eos: u32::MAX,
            },
            mme_page: BASE + 8192,
            mme_stride: 4096,
            tpc_ecb: FLAG + 4096,
            mme_sob: ID,
            tpc_sob: ID + 1,
            receipt: ID + 4,
            monitor: 640,
            shared_base: BASE,
            shared_bytes: 66 * 4096,
            sob_first: ID,
            sob_count: 8,
            mon_first: 640,
            mon_count: 24,
            quota: 3,
            ci_policy: CiPolicy::Drain,
        }
    }

    #[test]
    fn exact_command_and_pool_boundaries() {
        let p = plan();
        let w = p.encode(17, FLAG, 3).unwrap();
        assert_eq!(
            w[..29],
            [
                MIXED,
                17,
                64,
                61,
                ID + 2,
                ID + 3,
                3,
                2,
                0,
                128,
                4,
                u32::MAX,
                FLAG + 8192,
                0x1001_6001,
                4096,
                FLAG + 4096,
                ID,
                ID + 1,
                ID + 4,
                640,
                FLAG,
                66 * 4096,
                ID,
                8,
                640,
                24,
                3,
                1,
                3
            ]
        );
        assert_eq!(w[29..63], [0; 34]);
        assert_eq!(w[63], 17);
        assert!(p.encode(0, FLAG, 0).is_err());
        assert!(p.encode(1, FLAG, 64).is_err());
        assert!(p.encode(1, FLAG + 4096, 0).is_err());
        assert!(p.encode(1, FLAG + 65 * 4096, 0).is_err());
        assert!(Mixed { mme_stride: 0, ..p }.encode(1, FLAG, 0).is_ok());
        for invalid in [
            Mixed {
                step: Step {
                    stop: 128 + 4 * 63,
                    ..p.step
                },
                ..p
            },
            Mixed {
                mme_page: BASE + 3 * 4096,
                ..p
            },
            Mixed {
                mme_page: BASE + (1u64 << 32),
                ..p
            },
            Mixed {
                mme_stride: u32::MAX - 4095,
                ..p
            },
            Mixed {
                shared_bytes: u32::MAX,
                ..p
            },
            Mixed {
                shared_base: u64::MAX,
                ..p
            },
            Mixed {
                tpc_ecb: FLAG + 65 * 4096,
                ..p
            },
            Mixed {
                sob_first: 32767,
                ..p
            },
            Mixed { sob_count: 4, ..p },
            Mixed { mon_count: 1, ..p },
            Mixed {
                receipt: ID + 3,
                ..p
            },
            Mixed { monitor: 663, ..p },
            Mixed { quota: 0, ..p },
            Mixed { quota: 65, ..p },
        ] {
            assert!(invalid.encode(2, FLAG, 0).is_err(), "{invalid:?}");
        }
        assert_eq!(audit(9).unwrap()[0], AUDIT);
        assert!(audit(0).is_err());
    }

    #[test]
    fn check_every_ci_and_credit_across_counter_wrap() {
        let mut prev = [2044; WORKERS];
        for index in 0..126 {
            let total = (index + 1) * 64;
            let ci = core::array::from_fn(|i| (prev[i] + 64 * if i < 2 { 52 } else { 16 }) % 2048);
            let trace = Trace {
                begin: core::array::from_fn(|i| (i as u32 * 80).wrapping_sub(20)),
                end: core::array::from_fn(|i| (i as u32 * 80) + 20),
                ci,
                total,
                mme_credits: total * 52 / 1024,
                tpc_credits: total / 64,
                credit_ci: ((total * 52 / 1024 + total / 64) * 4) % 2048,
                steps: 64,
                seq: index + 1,
            };
            let verify = |t: Trace| t.check(&prev, total - 64, 64, index + 1);
            verify(trace).unwrap();
            for i in 0..WORKERS {
                let mut bad = trace;
                bad.ci[i] ^= 4;
                assert!(verify(bad).is_err());
            }
            let mut bad = trace;
            bad.begin[42] = bad.end[41];
            assert!(verify(bad).is_err());
            assert!(
                verify(Trace {
                    total: total - 1,
                    ..trace
                })
                .is_err()
            );
            assert!(
                verify(Trace {
                    mme_credits: trace.mme_credits + 1,
                    ..trace
                })
                .is_err()
            );
            assert!(
                verify(Trace {
                    credit_ci: trace.credit_ci ^ 4,
                    ..trace
                })
                .is_err()
            );
            prev = ci;
        }
    }
}
