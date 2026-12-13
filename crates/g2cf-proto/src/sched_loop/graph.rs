// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded V4 graph commands. The exclusive owner separately validates
//! every worker page, producer/consumer footprint and data dependency.
use super::Mixed;
use crate::{ProtoError, sched};

pub const CAP_GRAPH: u32 = 32;
pub const GRAPH_CAPS: u32 = sched::MIXED_CAPS | CAP_GRAPH;
pub const GRAPH: u32 = 0x3450_4f4c;
pub const MME_WAIT_FAULT: u32 = 30;
pub const TPC_WAIT_FAULT: u32 = 31;
const PAGE_COUNT: usize = 29;
const SCHEDULE: usize = 30;
const EDGE_SHIFT: u32 = 6;
const _: () = {
    assert!(PAGE_COUNT * 4 == 116);
    assert!(SCHEDULE * 4 == 120);
    assert!(SCHEDULE * 4 + sched::SLOTS as usize == 184);
    assert!(sched::SLOTS == 1 << EDGE_SHIFT);
};

/// Within-wave ordering. Each wave also depends on the entire prior wave.
/// MME always releases the corresponding eDMA ticket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Edge {
    /// The two compute groups have disjoint writes and no data hazard.
    Parallel = 0,
    /// Wait for the two MME workers and their monitor before TPC.
    MmeToTpc = 1,
    /// Wait for all 24 TPC workers and their monitor before MME.
    TpcToMme = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wave {
    /// Zero-based page index. The TPC series and eDMA stream always
    /// advance by one entry, including when the MME page is reused.
    pub mme: u8,
    pub edge: Edge,
}

/// One immutable, resumable schedule. Only the generation stamps and
/// cursor may change between a PAUSED reply and the next publication.
#[derive(Clone, Copy, Debug)]
pub struct Graph<'a> {
    pub plan: Mixed,
    /// Number of resident MME pages at `mme_page + i * mme_stride`.
    pub pages: u32,
    pub waves: &'a [Wave],
}

impl Graph<'_> {
    /// Encode a single stamped 256-byte snapshot. All 1–64 resident
    /// pages must be valid, including any not used in this invocation.
    pub fn encode(self, seq: u32, flag: u32, cursor: u32) -> Result<[u32; 64], ProtoError> {
        if !(1..=sched::SLOTS).contains(&self.pages)
            || (self.pages > 1 && self.plan.mme_stride == 0)
            || self.waves.len() != self.plan.step.limit as usize
        {
            return Err(ProtoError::OutOfRange);
        }
        let mut w = self.plan.encode_pages(seq, flag, cursor, self.pages)?;
        w[0] = GRAPH;
        w[PAGE_COUNT] = self.pages;
        for (i, &Wave { mme, edge }) in self.waves.iter().enumerate() {
            if u32::from(mme) >= self.pages {
                return Err(ProtoError::OutOfRange);
            }
            let op = u32::from(mme) | ((edge as u32) << EDGE_SHIFT);
            w[SCHEDULE + i / 4] |= op << (8 * (i % 4));
        }
        Ok(w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sched_loop::{CiPolicy, Step};

    const BASE: u64 = 0x1001_6001_5000_0000;
    const FLAG: u32 = BASE as u32;
    const WAVE: Wave = Wave {
        mme: 0,
        edge: Edge::Parallel,
    };

    fn graph(waves: &[Wave]) -> Graph<'_> {
        Graph {
            pages: 3,
            waves,
            plan: Mixed {
                step: Step {
                    limit: waves.len() as u32,
                    head: 63,
                    gate: 2,
                    completion: 3,
                    delta: 1,
                    payload: 128,
                    stride: 4,
                    eos: u32::MAX,
                    ..Step::default()
                },
                mme_page: BASE + 8192,
                mme_stride: 4096,
                tpc_ecb: FLAG + 4096,
                mme_sob: 0,
                tpc_sob: 1,
                receipt: 4,
                monitor: 0,
                shared_base: BASE,
                shared_bytes: 5 * 4096,
                sob_first: 0,
                sob_count: 5,
                mon_first: 0,
                mon_count: 2,
                quota: 1,
                ci_policy: CiPolicy::Drain,
            },
        }
    }

    #[test]
    fn exact_little_endian_schedule_and_legacy_padding() {
        let mut ops = [WAVE; 64];
        for (i, wave) in ops.iter_mut().enumerate() {
            wave.mme = [2, 1, 0, 2][i % 4];
            wave.edge = [
                Edge::Parallel,
                Edge::MmeToTpc,
                Edge::TpcToMme,
                Edge::MmeToTpc,
            ][i % 4];
        }
        for n in 1..=64 {
            let g = graph(&ops[..n]);
            let w = g.encode(42, FLAG, n as u32 - 1).unwrap();
            assert_eq!(
                (w[0], w[1], w[28], w[29], w[63]),
                (GRAPH, 42, n as u32 - 1, 3, 42)
            );
            for i in 0..64 {
                assert_eq!(
                    w[30 + i / 4].to_le_bytes()[i % 4],
                    if i < n {
                        [2, 0x41, 0x80, 0x42][i % 4]
                    } else {
                        0
                    }
                );
            }
            assert_eq!(w[46..63], [0; 17]);
            let old = Mixed {
                shared_bytes: 66 * 4096,
                ..g.plan
            }
            .encode(1, FLAG, 0)
            .unwrap();
            assert_eq!(old[29..63], [0; 34]);
        }
    }

    #[test]
    fn reject_invalid_last_selector_unused_page_and_boundaries() {
        let mut g = graph(&[WAVE; 2]);
        for p in [0, 4, 65, u32::MAX] {
            assert!(Graph { pages: p, ..g }.encode(1, FLAG, 0).is_err());
        }
        assert!(g.encode(1, FLAG + 4 * 4096, 0).is_err());
        assert!(g.encode(0, FLAG, 0).is_err());
        assert!(g.encode(1, FLAG, 2).is_err());
        assert!(
            Graph {
                waves: &[WAVE],
                ..g
            }
            .encode(1, FLAG, 0)
            .is_err()
        );
        for mme in [3, 64, 255] {
            assert!(
                graph(&[WAVE, Wave { mme, ..WAVE }])
                    .encode(1, FLAG, 0)
                    .is_err()
            );
        }
        g.plan.mme_stride = 0;
        assert!(g.encode(1, FLAG, 0).is_err());
        assert!(Graph { pages: 1, ..g }.encode(1, FLAG, 0).is_ok());
        let mut full = graph(
            &[Wave {
                mme: 63,
                edge: Edge::TpcToMme,
            }; 64],
        );
        full.pages = 64;
        full.plan.shared_bytes = 66 * 4096;
        assert_eq!(full.encode(1, FLAG, 63).unwrap()[45], 0xbfbf_bfbf);
        full.plan.shared_bytes -= 4096;
        assert!(full.encode(1, FLAG, 0).is_err());
    }
}
