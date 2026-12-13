// SPDX-License-Identifier: MIT OR Apache-2.0
//! Generic synthetic graph cases, exact CPU integer oracles, `--dag-reduction`
//! rounding-trap cases, and expected plan metadata audits for
//! `--dag-reduction-pipeline`.

use super::*;
use crate::packets::dag::DispatchInfo;
use crate::runtime::dag::compact::reduction::{
    ORACLE_K, ORACLE_N, ORACLE_PAIRED_BF16_DIGEST, ORACLE_PAIRED_FP32_DIGEST, oracle_digest,
    oracle_inputs,
};
use crate::tpc::Launch;
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm, Input, PairedReduction};

pub(super) const MAX_BATCH: usize = 20;
pub(super) const SMOKE_MAX_PER_ENGINE: usize = 8;
pub(super) const POISON: u8 = 0xa5;
pub(super) const SLOT_BODY: usize = 8192;
pub(super) const SLOT_PITCH: usize = SLOT_BODY + 2 * GUARD;
pub(super) const NUM_SLOTS: usize = 64;

pub(super) const B_EXACT_BYTES: usize = (ORACLE_K * ORACLE_N * 2) as usize;
pub(super) const B_EXPAND_BYTES: usize = 128 * 4096 * 2;
pub(super) const B_FOLD_BYTES: usize = 2048 * 128 * 2;
pub(super) const B_ID64_BYTES: usize = 64 * 64 * 2;

pub(super) const MULTI_A_BYTES: usize = 16 * 4096 * 2;
pub(super) const MULTI_BF16_BYTES: usize = 16 * 2048 * 2;
pub(super) const MULTI_FP32_BYTES: usize = 16 * 2048 * 4;
pub(super) const MULTI_TPC_BYTES: usize = 4 * 2048 * 2;

pub(super) fn exact_bf16_i32(v: i32) -> Result<u16> {
    let f = v as f32;
    let bits = f.to_bits();
    if v.abs() > 256 || (bits & 0xffff) != 0 {
        return Err(format!("unrepresentable exact BF16 integer {v}").into());
    }
    Ok((bits >> 16) as u16)
}

pub(super) fn exact_bf16_le(v: i32) -> Result<[u8; 2]> {
    Ok(exact_bf16_i32(v)?.to_le_bytes())
}

pub(super) fn exact_fp32_le(v: i32) -> [u8; 4] {
    (v as f32).to_le_bytes()
}

pub(super) fn guarded(body: &[u8]) -> Vec<u8> {
    let mut out = vec![POISON; body.len() + 2 * GUARD];
    out[GUARD..GUARD + body.len()].copy_from_slice(body);
    out
}

pub(super) fn guarded_body<'a>(actual: &'a [u8], label: &str) -> Result<&'a [u8]> {
    if actual.len() < 2 * GUARD {
        return Err(format!("{label}: shorter than guards").into());
    }
    let body_end = actual.len() - GUARD;
    if actual[..GUARD].iter().any(|&b| b != POISON) {
        return Err(format!("{label}: leading guard corrupted").into());
    }
    if actual[body_end..].iter().any(|&b| b != POISON) {
        return Err(format!("{label}: trailing guard corrupted").into());
    }
    Ok(&actual[GUARD..body_end])
}

/// Sparse exact `4096 × 2048` BF16 weight matrix reading BOTH K halves:
/// - `k0 = n` (first half `0..2048`): `+1.0`
/// - `k1 = 2048 + (n + 37) % 2048` (second half `2048..4096`):
///   `-1.0` if `n % 2 == 0`, `+1.0` if `n % 2 == 1`.
pub(super) fn build_b_exact() -> Result<Vec<u8>> {
    let mut buf = vec![0u8; B_EXACT_BYTES];
    let pos = exact_bf16_le(1)?;
    let neg = exact_bf16_le(-1)?;
    for n in 0..ORACLE_N as usize {
        let k0 = n;
        let off0 = 2 * (k0 * ORACLE_N as usize + n);
        buf[off0..off0 + 2].copy_from_slice(&pos);
        let k1 = 2048 + (n + 37) % 2048;
        let off1 = 2 * (k1 * ORACLE_N as usize + n);
        buf[off1..off1 + 2].copy_from_slice(if n % 2 == 0 { &neg } else { &pos });
    }
    Ok(buf)
}

/// Sparse exact `128 × 4096` BF16 weight matrix:
/// - `col in 0..2048`: copies `in[col % 64]` (`+1.0`)
/// - `col in 2048..4096`: copies `in[64 + col % 64]` (`+1.0`)
pub(super) fn build_b_expand() -> Result<Vec<u8>> {
    let mut buf = vec![0u8; B_EXPAND_BYTES];
    let one = exact_bf16_le(1)?;
    for col in 0..4096usize {
        let k = if col < 2048 { col % 64 } else { 64 + col % 64 };
        let off = 2 * (k * 4096 + col);
        buf[off..off + 2].copy_from_slice(&one);
    }
    Ok(buf)
}

/// Sparse exact `2048 × 128` BF16 weight matrix:
/// samples even reduction columns `k = col * 16` (`+1.0`).
pub(super) fn build_b_fold() -> Result<Vec<u8>> {
    let mut buf = vec![0u8; B_FOLD_BYTES];
    let one = exact_bf16_le(1)?;
    for col in 0..128usize {
        let k = col * 16;
        let off = 2 * (k * 128 + col);
        buf[off..off + 2].copy_from_slice(&one);
    }
    Ok(buf)
}

pub(super) fn build_b_id64() -> Result<Vec<u8>> {
    let mut buf = vec![0u8; B_ID64_BYTES];
    let one = exact_bf16_le(1)?;
    for k in 0..64usize {
        let off = 2 * (k * 64 + k);
        buf[off..off + 2].copy_from_slice(&one);
    }
    Ok(buf)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StepOp {
    /// Single-tile `1 × 128 × 4096` BF16 GEMM (`slot[src] -> slot[dst]`).
    Expand128 { src: usize, dst: usize },
    /// Single-tile `1 × 2048 × 128` BF16 GEMM (`slot[src] -> slot[dst]`).
    Fold2048 { src: usize, dst: usize },
    /// Single-tile `64 × 64 × 64` BF16 identity GEMM (`slot[src] -> slot[dst]`).
    Copy64 { src: usize, dst: usize },
    /// `PairedReduction` BF16 `1 × 4096 × 2048` on `b_exact` (`slot[src] -> slot[dst]`).
    RedBf16Exact { src: usize, dst: usize },
    /// `PairedReduction` FP32 `1 × 4096 × 2048` on `b_exact` (`slot[src] -> slot[dst]`).
    RedFp32Exact { src: usize, dst: usize },
    /// Multi-row `PairedReduction` BF16 `m × 4096 × 2048` on `b_exact` (`multi_a -> multi_bf16`).
    RedBf16MultiExact { m: u32 },
    /// Multi-row `PairedReduction` FP32 `m × 4096 × 2048` on `b_exact` (`multi_a -> multi_fp32`).
    RedFp32MultiExact { m: u32 },
    /// `BF16_ADD` on `4096` BF16 elements (`slot[src] -> slot[dst]`, 16 active boxes).
    TpcAdd4096 { src: usize, dst: usize, bias: i32 },
    /// `BF16_ADD` on `2048` BF16 elements (`slot[src] -> slot[dst]`, 16 active boxes).
    TpcAdd2048 { src: usize, dst: usize, bias: i32 },
    /// `BF16_ADD` on `m × 2048` BF16 elements (`multi_bf16 -> multi_tpc`, `m in {2, 4}`).
    TpcAddMultiBf16 { m: u32, bias: i32 },
    /// `--dag-reduction` rounding-trap oracle: `16 × 4096 × 2048` BF16 (`multi_a -> multi_bf16`).
    OracleRedBf16Multi16,
    /// `--dag-reduction` rounding-trap oracle: `16 × 4096 × 2048` FP32 (`multi_a -> multi_fp32`).
    OracleRedFp32Multi16,
    /// `--dag-reduction` rounding-trap oracle: single row `row` BF16 (`multi_a[row] -> slot[dst]`).
    OracleRedBf16Row { row: usize, dst: usize },
    /// `--dag-reduction` rounding-trap oracle: single row `row` FP32 (`multi_a[row] -> slot[dst]`).
    OracleRedFp32Row { row: usize, dst: usize },
}

impl StepOp {
    pub(super) fn is_tpc(self) -> bool {
        matches!(
            self,
            Self::TpcAdd4096 { .. } | Self::TpcAdd2048 { .. } | Self::TpcAddMultiBf16 { .. }
        )
    }

    pub(super) fn is_reduction(self) -> bool {
        matches!(
            self,
            Self::RedBf16Exact { .. }
                | Self::RedFp32Exact { .. }
                | Self::RedBf16MultiExact { .. }
                | Self::RedFp32MultiExact { .. }
                | Self::OracleRedBf16Multi16
                | Self::OracleRedFp32Multi16
                | Self::OracleRedBf16Row { .. }
                | Self::OracleRedFp32Row { .. }
        )
    }

    pub(super) fn mme_wds(self) -> u32 {
        if self.is_tpc() {
            0
        } else if self.is_reduction() {
            2
        } else {
            1
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Step {
    pub op: StepOp,
    pub after: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Case {
    /// Mixed MME/TPC chain with Expand -> TPC -> RedBf16 -> TPC -> Fold -> RedFp32 per stage.
    ExactMixedChain(usize),
    /// Dual (MME + TPC) virtual waits before BF16 & FP32 reductions + short-program Gemm tail.
    ExactDualWait,
    /// 7 Gemm64s + Reduction at WDs 7..8 straddling the 8-slot context ring (slots 7, 0) + TPC + FP32 Red + Gemms.
    ExactRingStraddle,
    /// Exact 20 physical MME WDs (8 BF16/FP32 reductions + 4 Gemms) + 8 TPCs in 1 batch.
    ExactLaneCap20,
    /// 19 Gemm64s + BF16 reduction + TPC (21 MME WDs -> splits 19 + 2 with external gate!).
    ExactLaneCapSplit,
    /// Multi-row (M=4) exact BF16 + FP32 reductions + dependent TPC.
    ExactMultiRow4,
    /// `--dag-reduction` rounding-trap oracle: M=16 BF16 + FP32 + dependent TPC + Gemm pair in 1 batch.
    OracleMultiRow16,
    /// `--dag-reduction` rounding-trap oracle: 16 single-row BF16 reductions + 16 TPCs (32 WDs -> 20 + 12).
    OracleRowSweepBf16,
    /// `--dag-reduction` rounding-trap oracle: 16 single-row FP32 reductions + 4 TPCs (32 WDs -> 20 + 12).
    OracleRowSweepFp32,
}

impl Case {
    pub(super) fn is_oracle(self) -> bool {
        matches!(
            self,
            Self::OracleMultiRow16 | Self::OracleRowSweepBf16 | Self::OracleRowSweepFp32
        )
    }

    pub(super) fn timed_in_full(self) -> bool {
        matches!(
            self,
            Self::ExactMixedChain(4)
                | Self::ExactLaneCap20
                | Self::OracleMultiRow16
                | Self::OracleRowSweepBf16
                | Self::OracleRowSweepFp32
        )
    }

    pub(super) fn smoke_cases() -> Vec<Self> {
        vec![
            Self::ExactMixedChain(1),
            Self::ExactDualWait,
            Self::ExactMultiRow4,
            Self::OracleMultiRow16,
        ]
    }

    pub(super) fn full_cases() -> Vec<Self> {
        vec![
            Self::ExactMixedChain(1),
            Self::ExactMixedChain(3),
            Self::ExactMixedChain(4),
            Self::ExactDualWait,
            Self::ExactRingStraddle,
            Self::ExactLaneCap20,
            Self::ExactLaneCapSplit,
            Self::ExactMultiRow4,
            Self::OracleMultiRow16,
            Self::OracleRowSweepBf16,
            Self::OracleRowSweepFp32,
        ]
    }

    pub(super) fn steps(self) -> Vec<Step> {
        let mut s = Vec::new();
        let mut next_slot = 2usize; // slot 0 = seed [1,128], slot 1 = seed [64,64] / [1,4096]
        let mut alloc = || {
            let id = next_slot;
            next_slot += 1;
            id
        };
        match self {
            Self::ExactMixedChain(stages) => {
                let mut prev = Vec::new();
                for stage in 0..stages {
                    let s_exp = alloc();
                    let n_exp = s.len();
                    s.push(Step {
                        op: StepOp::Expand128 { src: 0, dst: s_exp },
                        after: prev,
                    });
                    let s_tpc1 = alloc();
                    let n_tpc1 = s.len();
                    s.push(Step {
                        op: StepOp::TpcAdd4096 {
                            src: s_exp,
                            dst: s_tpc1,
                            bias: 1 + (stage as i32 % 2),
                        },
                        after: vec![n_exp],
                    });
                    let s_red = alloc();
                    let n_red = s.len();
                    s.push(Step {
                        op: StepOp::RedBf16Exact {
                            src: s_tpc1,
                            dst: s_red,
                        },
                        after: vec![n_tpc1],
                    });
                    let s_tpc2 = alloc();
                    let n_tpc2 = s.len();
                    s.push(Step {
                        op: StepOp::TpcAdd2048 {
                            src: s_red,
                            dst: s_tpc2,
                            bias: 1 + (stage as i32 % 3),
                        },
                        after: vec![n_red],
                    });
                    let s_fold = alloc();
                    let n_fold = s.len();
                    s.push(Step {
                        op: StepOp::Fold2048 {
                            src: s_tpc2,
                            dst: s_fold,
                        },
                        after: vec![n_tpc2],
                    });
                    let s_fp = alloc();
                    let n_fp = s.len();
                    s.push(Step {
                        op: StepOp::RedFp32Exact {
                            src: s_tpc1,
                            dst: s_fp,
                        },
                        after: vec![n_tpc1, n_fold],
                    });
                    prev = vec![n_fp];
                }
            }
            Self::ExactDualWait => {
                // Node 0: Copy64 (MME virt 1), Node 1: TpcAdd4096 (TPC virt 1)
                let s0 = alloc();
                let s1 = alloc();
                let s2 = alloc();
                let s3 = alloc();
                let s4 = alloc();
                let s5 = alloc();
                let s6 = alloc();
                s.push(Step {
                    op: StepOp::Copy64 { src: 1, dst: s0 },
                    after: vec![],
                });
                s.push(Step {
                    op: StepOp::TpcAdd4096 {
                        src: 1,
                        dst: s1,
                        bias: 2,
                    },
                    after: vec![],
                });
                // Dual wait (MME + TPC) on partial WD of BF16 reduction!
                s.push(Step {
                    op: StepOp::RedBf16Exact { src: s1, dst: s2 },
                    after: vec![0, 1],
                });
                // TPC reads BF16 reduction output (waits on MME virt 2, NOT phys WD 3!)
                s.push(Step {
                    op: StepOp::TpcAdd2048 {
                        src: s2,
                        dst: s3,
                        bias: 3,
                    },
                    after: vec![2],
                });
                // FP32 reduction waits on BF16 reduction & TPC
                s.push(Step {
                    op: StepOp::RedFp32Exact { src: s1, dst: s4 },
                    after: vec![2, 3],
                });
                // Two ordinary Gemms after reduction (1st full reload, 2nd short delta!)
                s.push(Step {
                    op: StepOp::Copy64 { src: s0, dst: s5 },
                    after: vec![4],
                });
                s.push(Step {
                    op: StepOp::Copy64 { src: s0, dst: s6 },
                    after: vec![4],
                });
            }
            Self::ExactRingStraddle => {
                // 7 Gemm64s (WDs 0..6) -> BF16 Reduction at WDs 7..8 (straddles 8-slot ring!)
                // -> TPC -> FP32 Reduction (WDs 9..10) -> 2 Gemm64s (WDs 11..12)
                let mut cur = 1usize;
                for i in 0..7usize {
                    let dst = alloc();
                    s.push(Step {
                        op: StepOp::Copy64 { src: cur, dst },
                        after: i.checked_sub(1).into_iter().collect(),
                    });
                    cur = dst;
                }
                let s_tpc0 = alloc();
                let n_tpc0 = s.len();
                s.push(Step {
                    op: StepOp::TpcAdd4096 {
                        src: cur,
                        dst: s_tpc0,
                        bias: 1,
                    },
                    after: vec![6],
                });
                let s_red = alloc();
                let n_red = s.len();
                s.push(Step {
                    op: StepOp::RedBf16Exact {
                        src: s_tpc0,
                        dst: s_red,
                    },
                    after: vec![n_tpc0],
                });
                let s_tpc1 = alloc();
                let n_tpc1 = s.len();
                s.push(Step {
                    op: StepOp::TpcAdd2048 {
                        src: s_red,
                        dst: s_tpc1,
                        bias: 2,
                    },
                    after: vec![n_red],
                });
                let s_fp = alloc();
                let n_fp = s.len();
                s.push(Step {
                    op: StepOp::RedFp32Exact {
                        src: s_tpc0,
                        dst: s_fp,
                    },
                    after: vec![n_tpc1],
                });
                let s_g1 = alloc();
                let s_g2 = alloc();
                s.push(Step {
                    op: StepOp::Copy64 {
                        src: cur,
                        dst: s_g1,
                    },
                    after: vec![n_fp],
                });
                s.push(Step {
                    op: StepOp::Copy64 {
                        src: cur,
                        dst: s_g2,
                    },
                    after: vec![n_fp],
                });
            }
            Self::ExactLaneCap20 => {
                // Exact 20 physical MME WDs: 4x (Copy64 + RedBf16 + Tpc2048 + RedFp32 + Tpc4096) ->
                // Wait: 4 * (1 + 2 + 2) = 20 MME WDs, 8 TPC WDs -> 1 single batch!
                let mut prev = Vec::new();
                for stage in 0..4usize {
                    let s_c = alloc();
                    let n_c = s.len();
                    s.push(Step {
                        op: StepOp::Copy64 { src: 1, dst: s_c },
                        after: prev,
                    });
                    let s_t0 = alloc();
                    let n_t0 = s.len();
                    s.push(Step {
                        op: StepOp::TpcAdd4096 {
                            src: s_c,
                            dst: s_t0,
                            bias: 1 + (stage as i32 % 2),
                        },
                        after: vec![n_c],
                    });
                    let s_rb = alloc();
                    let n_rb = s.len();
                    s.push(Step {
                        op: StepOp::RedBf16Exact {
                            src: s_t0,
                            dst: s_rb,
                        },
                        after: vec![n_t0],
                    });
                    let s_t1 = alloc();
                    let n_t1 = s.len();
                    s.push(Step {
                        op: StepOp::TpcAdd2048 {
                            src: s_rb,
                            dst: s_t1,
                            bias: 1,
                        },
                        after: vec![n_rb],
                    });
                    let s_rf = alloc();
                    let n_rf = s.len();
                    s.push(Step {
                        op: StepOp::RedFp32Exact {
                            src: s_t0,
                            dst: s_rf,
                        },
                        after: vec![n_t1],
                    });
                    prev = vec![n_rf];
                }
            }
            Self::ExactLaneCapSplit => {
                // 19 Copy64s (19 MME WDs) + TPC4096 -> BF16 Red (2 WDs -> 19 + 2 = 21 > 20 -> batch 1!)
                // + TPC2048 -> Copy64 (packed with Red in batch 1!).
                for i in 0..19usize {
                    let dst = alloc();
                    s.push(Step {
                        op: StepOp::Copy64 { src: 1, dst },
                        after: i.checked_sub(1).into_iter().collect(),
                    });
                }
                let s_t0 = alloc();
                let n_t0 = s.len();
                s.push(Step {
                    op: StepOp::TpcAdd4096 {
                        src: 20, // output of Copy64 #18
                        dst: s_t0,
                        bias: 2,
                    },
                    after: vec![18],
                });
                // Reduction forced to batch 1 WD 0 with external SM2 TPC gate on n_t0!
                let s_red = alloc();
                let n_red = s.len();
                s.push(Step {
                    op: StepOp::RedBf16Exact {
                        src: s_t0,
                        dst: s_red,
                    },
                    after: vec![n_t0],
                });
                let s_t1 = alloc();
                let n_t1 = s.len();
                s.push(Step {
                    op: StepOp::TpcAdd2048 {
                        src: s_red,
                        dst: s_t1,
                        bias: 1,
                    },
                    after: vec![n_red],
                });
                let s_fold = alloc();
                s.push(Step {
                    op: StepOp::Fold2048 {
                        src: s_t1,
                        dst: s_fold,
                    },
                    after: vec![n_t1],
                });
            }
            Self::ExactMultiRow4 => {
                // Multi-row M=4 BF16 + FP32 reductions + dependent 4-row BF16_ADD + Copy64.
                let s0 = alloc();
                s.push(Step {
                    op: StepOp::Copy64 { src: 1, dst: s0 },
                    after: vec![],
                });
                s.push(Step {
                    op: StepOp::RedBf16MultiExact { m: 4 },
                    after: vec![0],
                });
                s.push(Step {
                    op: StepOp::TpcAddMultiBf16 { m: 4, bias: 2 },
                    after: vec![1],
                });
                s.push(Step {
                    op: StepOp::RedFp32MultiExact { m: 4 },
                    after: vec![2],
                });
            }
            Self::OracleMultiRow16 => {
                // 16-row `--dag-reduction` rounding-trap oracle in ONE mixed pipeline batch!
                let s0 = alloc();
                let s1 = alloc();
                let s2 = alloc();
                s.push(Step {
                    op: StepOp::Copy64 { src: 1, dst: s0 },
                    after: vec![],
                });
                s.push(Step {
                    op: StepOp::OracleRedBf16Multi16,
                    after: vec![0],
                });
                // Dependent BF16_ADD on first 2 rows (4096 elems) of the rounding-trap BF16 output!
                s.push(Step {
                    op: StepOp::TpcAddMultiBf16 { m: 2, bias: 1 },
                    after: vec![1],
                });
                s.push(Step {
                    op: StepOp::OracleRedFp32Multi16,
                    after: vec![1, 2],
                });
                s.push(Step {
                    op: StepOp::Copy64 { src: s0, dst: s1 },
                    after: vec![3],
                });
                s.push(Step {
                    op: StepOp::Copy64 { src: s0, dst: s2 },
                    after: vec![3],
                });
            }
            Self::OracleRowSweepBf16 => {
                // 16 single-row BF16 oracle reductions + 16 dependent BF16_ADD TPCs ->
                // 32 physical MME WDs -> 2 batches (20 WDs + 12 WDs) crossing lane cap & ring wrap!
                let mut prev = Vec::new();
                for row in 0..16usize {
                    let s_red = alloc();
                    let n_red = s.len();
                    s.push(Step {
                        op: StepOp::OracleRedBf16Row { row, dst: s_red },
                        after: prev,
                    });
                    let s_tpc = alloc();
                    let n_tpc = s.len();
                    s.push(Step {
                        op: StepOp::TpcAdd2048 {
                            src: s_red,
                            dst: s_tpc,
                            bias: 1 + (row as i32 % 2),
                        },
                        after: vec![n_red],
                    });
                    prev = vec![n_tpc];
                }
            }
            Self::OracleRowSweepFp32 => {
                // 16 single-row FP32 oracle reductions + 4 interleaved Copy64/TPC steps ->
                // 32 reduction WDs across 2 batches (20 + 12)!
                let mut prev = Vec::new();
                for row in 0..16usize {
                    let s_fp = alloc();
                    let n_fp = s.len();
                    s.push(Step {
                        op: StepOp::OracleRedFp32Row { row, dst: s_fp },
                        after: prev,
                    });
                    if row % 4 == 3 {
                        let s_tpc = alloc();
                        let n_tpc = s.len();
                        s.push(Step {
                            op: StepOp::TpcAdd4096 {
                                src: 1,
                                dst: s_tpc,
                                bias: 1 + (row as i32 / 4),
                            },
                            after: vec![n_fp],
                        });
                        prev = vec![n_tpc];
                    } else {
                        prev = vec![n_fp];
                    }
                }
            }
        }
        s
    }
}

/// Exact CPU integer reference for all non-oracle cases, producing initial and
/// expected guarded buffers `(scratch, multi_a, multi_bf16, multi_fp32, multi_tpc)`.
pub(super) struct TrialBuffers {
    pub scratch_in: Vec<u8>,
    pub scratch_exp: Option<Vec<u8>>,
    pub multi_a_in: Vec<u8>,
    pub multi_bf16_exp: Option<Vec<u8>>,
    pub multi_fp32_exp: Option<Vec<u8>>,
    pub multi_tpc_exp: Option<Vec<u8>>,
}

fn eval_b_exact_row(a: &[i32]) -> Vec<i32> {
    (0..ORACLE_N as usize)
        .map(|n| {
            let x0 = a[n];
            let x1 = a[2048 + (n + 37) % 2048];
            if n % 2 == 0 { x0 - x1 } else { x0 + x1 }
        })
        .collect()
}

pub(super) fn build_trial_buffers(
    case: Case,
    steps: &[Step],
    oracle_a: &[u8],
    seed: usize,
) -> Result<TrialBuffers> {
    // Seed slot 0 ([1, 128] BF16) and slot 1 ([64, 64] / [1, 4096] BF16) with exact integers:
    // Half 0 (0..2048 / 0..64) in [33, 48], half 1 (2048..4096 / 64..128) in [1, 16].
    let seed128: Vec<i32> = (0..128usize)
        .map(|i| {
            if i < 64 {
                33 + ((seed * 7 + i * 5) % 16) as i32
            } else {
                1 + ((seed * 11 + i * 3) % 16) as i32
            }
        })
        .collect();
    let seed4096: Vec<i32> = (0..4096usize)
        .map(|i| {
            if i < 2048 {
                33 + ((seed * 7 + (i % 64) * 5 + (i / 64) * 3) % 16) as i32
            } else {
                1 + ((seed * 13 + (i % 64) * 7 + (i / 64) * 5) % 16) as i32
            }
        })
        .collect();

    let mut scratch_in = vec![POISON; NUM_SLOTS * SLOT_PITCH];
    for (i, &v) in seed128.iter().enumerate() {
        scratch_in[GUARD + 2 * i..GUARD + 2 * i + 2].copy_from_slice(&exact_bf16_le(v)?);
    }
    for (i, &v) in seed4096.iter().enumerate() {
        scratch_in[SLOT_PITCH + GUARD + 2 * i..SLOT_PITCH + GUARD + 2 * i + 2]
            .copy_from_slice(&exact_bf16_le(v)?);
    }

    if case.is_oracle() {
        return Ok(TrialBuffers {
            scratch_in,
            scratch_exp: None,
            multi_a_in: guarded(oracle_a),
            multi_bf16_exp: None,
            multi_fp32_exp: None,
            multi_tpc_exp: None,
        });
    }

    // Build exact multi_a (4 rows used by ExactMultiRow4, remaining 12 rows exact too).
    let mut multi_a_vals = Vec::with_capacity(16);
    let mut multi_a_body = Vec::with_capacity(MULTI_A_BYTES);
    for r in 0..16usize {
        let row: Vec<i32> = (0..4096usize)
            .map(|k| {
                if k < 2048 {
                    33 + ((seed * 5 + r * 3 + k * 7) % 16) as i32
                } else {
                    1 + ((seed * 11 + r * 5 + k * 3) % 16) as i32
                }
            })
            .collect();
        for &v in &row {
            multi_a_body.extend_from_slice(&exact_bf16_le(v)?);
        }
        multi_a_vals.push(row);
    }

    let mut slot_vals: Vec<Option<Vec<i32>>> = vec![None; NUM_SLOTS];
    slot_vals[0] = Some(seed128);
    slot_vals[1] = Some(seed4096);

    let mut scratch_exp = scratch_in.clone();
    let mut multi_bf16_exp = vec![POISON; MULTI_BF16_BYTES + 2 * GUARD];
    let mut multi_fp32_exp = vec![POISON; MULTI_FP32_BYTES + 2 * GUARD];
    let mut multi_tpc_exp = vec![POISON; MULTI_TPC_BYTES + 2 * GUARD];
    let mut multi_bf16_vals: Option<Vec<Vec<i32>>> = None;

    for (idx, step) in steps.iter().enumerate() {
        match step.op {
            StepOp::Expand128 { src, dst } => {
                let input = slot_vals[src].as_ref().ok_or("missing expand input")?;
                let out: Vec<i32> = (0..4096)
                    .map(|c| {
                        if c < 2048 {
                            input[c % 64]
                        } else {
                            input[64 + c % 64]
                        }
                    })
                    .collect();
                let base = dst * SLOT_PITCH + GUARD;
                for (i, &v) in out.iter().enumerate() {
                    scratch_exp[base + 2 * i..base + 2 * i + 2].copy_from_slice(&exact_bf16_le(v)?);
                }
                slot_vals[dst] = Some(out);
            }
            StepOp::Fold2048 { src, dst } => {
                let input = slot_vals[src].as_ref().ok_or("missing fold input")?;
                let out: Vec<i32> = (0..128).map(|c| input[c * 16]).collect();
                let base = dst * SLOT_PITCH + GUARD;
                for (i, &v) in out.iter().enumerate() {
                    scratch_exp[base + 2 * i..base + 2 * i + 2].copy_from_slice(&exact_bf16_le(v)?);
                }
                slot_vals[dst] = Some(out);
            }
            StepOp::Copy64 { src, dst } => {
                let input = slot_vals[src].as_ref().ok_or("missing copy input")?.clone();
                let base = dst * SLOT_PITCH + GUARD;
                for (i, &v) in input.iter().enumerate() {
                    scratch_exp[base + 2 * i..base + 2 * i + 2].copy_from_slice(&exact_bf16_le(v)?);
                }
                slot_vals[dst] = Some(input);
            }
            StepOp::RedBf16Exact { src, dst } => {
                let input = slot_vals[src].as_ref().ok_or("missing red bf16 input")?;
                let out = eval_b_exact_row(input);
                let base = dst * SLOT_PITCH + GUARD;
                for (i, &v) in out.iter().enumerate() {
                    scratch_exp[base + 2 * i..base + 2 * i + 2].copy_from_slice(&exact_bf16_le(v)?);
                }
                slot_vals[dst] = Some(out);
            }
            StepOp::RedFp32Exact { src, dst } => {
                let input = slot_vals[src].as_ref().ok_or("missing red fp32 input")?;
                let out = eval_b_exact_row(input);
                let base = dst * SLOT_PITCH + GUARD;
                for (i, &v) in out.iter().enumerate() {
                    scratch_exp[base + 4 * i..base + 4 * i + 4].copy_from_slice(&exact_fp32_le(v));
                }
                slot_vals[dst] = Some(out);
            }
            StepOp::TpcAdd4096 { src, dst, bias } | StepOp::TpcAdd2048 { src, dst, bias } => {
                let input = slot_vals[src].as_ref().ok_or("missing tpc input")?;
                let out: Vec<i32> = input.iter().map(|&v| v + bias).collect();
                let base = dst * SLOT_PITCH + GUARD;
                for (i, &v) in out.iter().enumerate() {
                    scratch_exp[base + 2 * i..base + 2 * i + 2].copy_from_slice(&exact_bf16_le(v)?);
                }
                slot_vals[dst] = Some(out);
            }
            StepOp::RedBf16MultiExact { m } => {
                let mut rows = Vec::with_capacity(m as usize);
                for (r, a_row) in multi_a_vals.iter().take(m as usize).enumerate() {
                    let out = eval_b_exact_row(a_row);
                    let base = GUARD + r * 2048 * 2;
                    for (i, &v) in out.iter().enumerate() {
                        multi_bf16_exp[base + 2 * i..base + 2 * i + 2]
                            .copy_from_slice(&exact_bf16_le(v)?);
                    }
                    rows.push(out);
                }
                multi_bf16_vals = Some(rows);
            }
            StepOp::RedFp32MultiExact { m } => {
                for (r, a_row) in multi_a_vals.iter().take(m as usize).enumerate() {
                    let out = eval_b_exact_row(a_row);
                    let base = GUARD + r * 2048 * 4;
                    for (i, &v) in out.iter().enumerate() {
                        multi_fp32_exp[base + 4 * i..base + 4 * i + 4]
                            .copy_from_slice(&exact_fp32_le(v));
                    }
                }
            }
            StepOp::TpcAddMultiBf16 { m, bias } => {
                let rows = multi_bf16_vals.as_ref().ok_or("missing multi bf16 input")?;
                for (r, row) in rows.iter().take(m as usize).enumerate() {
                    let base = GUARD + r * 2048 * 2;
                    for (i, &v) in row.iter().enumerate() {
                        multi_tpc_exp[base + 2 * i..base + 2 * i + 2]
                            .copy_from_slice(&exact_bf16_le(v + bias)?);
                    }
                }
            }
            StepOp::OracleRedBf16Multi16
            | StepOp::OracleRedFp32Multi16
            | StepOp::OracleRedBf16Row { .. }
            | StepOp::OracleRedFp32Row { .. } => {
                return Err(format!("oracle op in exact reference at step {idx}").into());
            }
        }
    }

    Ok(TrialBuffers {
        scratch_in,
        scratch_exp: Some(scratch_exp),
        multi_a_in: guarded(&multi_a_body),
        multi_bf16_exp: Some(multi_bf16_exp),
        multi_fp32_exp: Some(multi_fp32_exp),
        multi_tpc_exp: Some(multi_tpc_exp),
    })
}

/// Verify the `--dag-reduction` rounding-trap SHA-256 digests on downloaded outputs.
pub(super) fn verify_oracle_digests(
    case: Case,
    steps: &[Step],
    scratch: &[u8],
    multi_bf16: &[u8],
    multi_fp32: &[u8],
) -> Result<()> {
    match case {
        Case::OracleMultiRow16 => {
            let bf_body = guarded_body(multi_bf16, "oracle multi_bf16")?;
            let fp_body = guarded_body(multi_fp32, "oracle multi_fp32")?;
            oracle_digest(bf_body, ORACLE_PAIRED_BF16_DIGEST)?;
            oracle_digest(fp_body, ORACLE_PAIRED_FP32_DIGEST)?;
        }
        Case::OracleRowSweepBf16 => {
            let mut rows = Vec::with_capacity(16 * 2048 * 2);
            for step in steps {
                if let StepOp::OracleRedBf16Row { dst, .. } = step.op {
                    let slot = &scratch[dst * SLOT_PITCH..(dst + 1) * SLOT_PITCH];
                    let body = guarded_body(slot, "oracle row bf16")?;
                    rows.extend_from_slice(&body[..4096]);
                    if body[4096..].iter().any(|&b| b != POISON) {
                        return Err("oracle bf16 row trailing poison corrupted".into());
                    }
                }
            }
            oracle_digest(&rows, ORACLE_PAIRED_BF16_DIGEST)?;
        }
        Case::OracleRowSweepFp32 => {
            let mut rows = Vec::with_capacity(16 * 2048 * 4);
            for step in steps {
                if let StepOp::OracleRedFp32Row { dst, .. } = step.op {
                    let slot = &scratch[dst * SLOT_PITCH..(dst + 1) * SLOT_PITCH];
                    let body = guarded_body(slot, "oracle row fp32")?;
                    rows.extend_from_slice(body);
                }
            }
            oracle_digest(&rows, ORACLE_PAIRED_FP32_DIGEST)?;
        }
        _ => {}
    }
    Ok(())
}

/// Bind `Step`s into `packets::dag::Node`s using caller-provided spans and a TPC
/// launch constructor (shared identically by live `DagBinder` and offline tests).
#[allow(clippy::too_many_arguments)]
pub(super) fn bind_nodes(
    steps: &[Step],
    scratch: Span,
    multi_a: Span,
    multi_bf16: Span,
    multi_fp32: Span,
    multi_tpc: Span,
    b_oracle: Span,
    b_exact: Span,
    b_expand: Span,
    b_fold: Span,
    b_id64: Span,
    mut make_tpc: impl FnMut(&[Tensor], &[u32], IndexSpace, Cache) -> Result<Launch>,
) -> Result<Vec<Node>> {
    let slot = |i: usize, len: u64| -> Result<Span> {
        Ok(scratch.subspan((i * SLOT_PITCH + GUARD) as u64, len)?)
    };
    let ma = multi_a.subspan(GUARD as u64, MULTI_A_BYTES as u64)?;
    let mb = multi_bf16.subspan(GUARD as u64, MULTI_BF16_BYTES as u64)?;
    let mf = multi_fp32.subspan(GUARD as u64, MULTI_FP32_BYTES as u64)?;
    let mt = multi_tpc.subspan(GUARD as u64, MULTI_TPC_BYTES as u64)?;

    let mut nodes = Vec::with_capacity(steps.len());
    let mut seen_tpc = false;
    let mut next_cache = || {
        if seen_tpc {
            Cache::Resident
        } else {
            seen_tpc = true;
            Cache::Prefetch
        }
    };

    for step in steps {
        let op = match step.op {
            StepOp::Expand128 { src, dst } => {
                let a = slot(src, 256)?;
                let c = slot(dst, 8192)?;
                let g = Gemm::bf16(
                    1,
                    128,
                    4096,
                    Bf16Matrix::new(a.address(), a.bytes(), 128),
                    Bf16Matrix::new(b_expand.address(), b_expand.bytes(), 4096),
                    Bf16Matrix::new(c.address(), c.bytes(), 4096),
                )?;
                if g.tile_count() != 1 {
                    return Err("Expand128 must be single-tile".into());
                }
                Operation::Gemm(g)
            }
            StepOp::Fold2048 { src, dst } => {
                let a = slot(src, 4096)?;
                let c = slot(dst, 256)?;
                let g = Gemm::bf16(
                    1,
                    2048,
                    128,
                    Bf16Matrix::new(a.address(), a.bytes(), 2048),
                    Bf16Matrix::new(b_fold.address(), b_fold.bytes(), 128),
                    Bf16Matrix::new(c.address(), c.bytes(), 128),
                )?;
                if g.tile_count() != 1 {
                    return Err("Fold2048 must be single-tile".into());
                }
                Operation::Gemm(g)
            }
            StepOp::Copy64 { src, dst } => {
                let a = slot(src, 8192)?;
                let c = slot(dst, 8192)?;
                let g = Gemm::contiguous(
                    64,
                    64,
                    64,
                    Input::Bf16,
                    a.address(),
                    b_id64.address(),
                    c.address(),
                )?;
                Operation::Gemm(g)
            }
            StepOp::RedBf16Exact { src, dst } => {
                let a = slot(src, 8192)?;
                let c = slot(dst, 4096)?;
                let g = Gemm::bf16(
                    1,
                    ORACLE_K,
                    ORACLE_N,
                    Bf16Matrix::new(a.address(), a.bytes(), ORACLE_K),
                    Bf16Matrix::new(b_exact.address(), b_exact.bytes(), ORACLE_N),
                    Bf16Matrix::new(c.address(), c.bytes(), ORACLE_N),
                )?;
                Operation::Reduction(PairedReduction::bf16(g).ok_or("BF16 pair")?)
            }
            StepOp::RedFp32Exact { src, dst } => {
                let a = slot(src, 8192)?;
                let c = slot(dst, 8192)?;
                let g = Fp32Gemm::new(
                    1,
                    ORACLE_K,
                    ORACLE_N,
                    BLayout::Kn,
                    Bf16Matrix::new(a.address(), a.bytes(), ORACLE_K),
                    Bf16Matrix::new(b_exact.address(), b_exact.bytes(), ORACLE_N),
                    Fp32Matrix::new(c.address(), c.bytes(), ORACLE_N),
                )?;
                Operation::Reduction(PairedReduction::fp32(g).ok_or("FP32 pair")?)
            }
            StepOp::RedBf16MultiExact { m } => {
                let a = ma.subspan(0, u64::from(m) * 8192)?;
                let c = mb.subspan(0, u64::from(m) * 4096)?;
                let g = Gemm::bf16(
                    m,
                    ORACLE_K,
                    ORACLE_N,
                    Bf16Matrix::new(a.address(), a.bytes(), ORACLE_K),
                    Bf16Matrix::new(b_exact.address(), b_exact.bytes(), ORACLE_N),
                    Bf16Matrix::new(c.address(), c.bytes(), ORACLE_N),
                )?;
                Operation::Reduction(PairedReduction::bf16(g).ok_or("multi BF16 pair")?)
            }
            StepOp::RedFp32MultiExact { m } => {
                let a = ma.subspan(0, u64::from(m) * 8192)?;
                let c = mf.subspan(0, u64::from(m) * 8192)?;
                let g = Fp32Gemm::new(
                    m,
                    ORACLE_K,
                    ORACLE_N,
                    BLayout::Kn,
                    Bf16Matrix::new(a.address(), a.bytes(), ORACLE_K),
                    Bf16Matrix::new(b_exact.address(), b_exact.bytes(), ORACLE_N),
                    Fp32Matrix::new(c.address(), c.bytes(), ORACLE_N),
                )?;
                Operation::Reduction(PairedReduction::fp32(g).ok_or("multi FP32 pair")?)
            }
            StepOp::OracleRedBf16Multi16 => {
                let g = Gemm::bf16(
                    16,
                    ORACLE_K,
                    ORACLE_N,
                    Bf16Matrix::new(ma.address(), ma.bytes(), ORACLE_K),
                    Bf16Matrix::new(b_oracle.address(), b_oracle.bytes(), ORACLE_N),
                    Bf16Matrix::new(mb.address(), mb.bytes(), ORACLE_N),
                )?;
                Operation::Reduction(PairedReduction::bf16(g).ok_or("oracle BF16 pair")?)
            }
            StepOp::OracleRedFp32Multi16 => {
                let g = Fp32Gemm::new(
                    16,
                    ORACLE_K,
                    ORACLE_N,
                    BLayout::Kn,
                    Bf16Matrix::new(ma.address(), ma.bytes(), ORACLE_K),
                    Bf16Matrix::new(b_oracle.address(), b_oracle.bytes(), ORACLE_N),
                    Fp32Matrix::new(mf.address(), mf.bytes(), ORACLE_N),
                )?;
                Operation::Reduction(PairedReduction::fp32(g).ok_or("oracle FP32 pair")?)
            }
            StepOp::OracleRedBf16Row { row, dst } => {
                let a = ma.subspan(row as u64 * 8192, 8192)?;
                let c = slot(dst, 4096)?;
                let g = Gemm::bf16(
                    1,
                    ORACLE_K,
                    ORACLE_N,
                    Bf16Matrix::new(a.address(), a.bytes(), ORACLE_K),
                    Bf16Matrix::new(b_oracle.address(), b_oracle.bytes(), ORACLE_N),
                    Bf16Matrix::new(c.address(), c.bytes(), ORACLE_N),
                )?;
                Operation::Reduction(PairedReduction::bf16(g).ok_or("oracle row BF16 pair")?)
            }
            StepOp::OracleRedFp32Row { row, dst } => {
                let a = ma.subspan(row as u64 * 8192, 8192)?;
                let c = slot(dst, 8192)?;
                let g = Fp32Gemm::new(
                    1,
                    ORACLE_K,
                    ORACLE_N,
                    BLayout::Kn,
                    Bf16Matrix::new(a.address(), a.bytes(), ORACLE_K),
                    Bf16Matrix::new(b_oracle.address(), b_oracle.bytes(), ORACLE_N),
                    Fp32Matrix::new(c.address(), c.bytes(), ORACLE_N),
                )?;
                Operation::Reduction(PairedReduction::fp32(g).ok_or("oracle row FP32 pair")?)
            }
            StepOp::TpcAdd4096 { src, dst, bias } => {
                let cache = next_cache();
                Operation::Tpc(make_tpc(
                    &[
                        Tensor::dense(slot(src, 8192)?, &[128, 32])?,
                        Tensor::dense(slot(dst, 8192)?, &[128, 32])?,
                    ],
                    &[u32::from(exact_bf16_i32(bias)?)],
                    IndexSpace {
                        base: [0; 5],
                        grid: [1, 32, 1, 1, 1],
                        box_size: [1, 2, 1, 1, 1],
                        first_tpc: 0,
                    },
                    cache,
                )?)
            }
            StepOp::TpcAdd2048 { src, dst, bias } => {
                let cache = next_cache();
                Operation::Tpc(make_tpc(
                    &[
                        Tensor::dense(slot(src, 4096)?, &[128, 16])?,
                        Tensor::dense(slot(dst, 4096)?, &[128, 16])?,
                    ],
                    &[u32::from(exact_bf16_i32(bias)?)],
                    IndexSpace {
                        base: [0; 5],
                        grid: [1, 16, 1, 1, 1],
                        box_size: [1, 1, 1, 1, 1],
                        first_tpc: 0,
                    },
                    cache,
                )?)
            }
            StepOp::TpcAddMultiBf16 { m, bias } => {
                let cache = next_cache();
                let vecs = 16 * m;
                let bytes = u64::from(m) * 4096;
                Operation::Tpc(make_tpc(
                    &[
                        Tensor::dense(mb.subspan(0, bytes)?, &[128, vecs])?,
                        Tensor::dense(mt.subspan(0, bytes)?, &[128, vecs])?,
                    ],
                    &[u32::from(exact_bf16_i32(bias)?)],
                    IndexSpace {
                        base: [0; 5],
                        grid: [1, vecs, 1, 1, 1],
                        box_size: [1, m, 1, 1, 1],
                        first_tpc: 0,
                    },
                    cache,
                )?)
            }
        };
        nodes.push(Node {
            op,
            after: step.after.clone(),
        });
    }
    Ok(nodes)
}

/// Audit a prepared plan's dispatch map against `steps`, returning expected
/// per-work-dispatch worker rank counts and total worker slots.
pub(super) fn audit_dispatch_ranks(
    map: &[DispatchInfo],
    dispatch_nodes: impl Fn(usize) -> Option<Vec<usize>>,
    steps: &[Step],
) -> Result<(Vec<DispatchRanks>, usize)> {
    let mut covered = vec![false; steps.len()];
    let mut out = Vec::new();
    let mut total_workers = 0usize;
    for (d, info) in map.iter().enumerate() {
        match info {
            DispatchInfo::Work { tile: 0, .. } => {
                let ids =
                    dispatch_nodes(d).ok_or_else(|| format!("missing dispatch_nodes({d})"))?;
                let mut mme = false;
                let mut tpc = false;
                for &id in &ids {
                    if id >= steps.len() || covered[id] {
                        return Err(
                            format!("duplicate or invalid node {id} at dispatch {d}").into()
                        );
                    }
                    covered[id] = true;
                    if steps[id].op.is_tpc() {
                        tpc = true;
                    } else {
                        mme = true;
                    }
                }
                let ranks = [if mme { 2 } else { 0 }, if tpc { 24 } else { 0 }];
                total_workers += (ranks[0] + ranks[1]) as usize;
                out.push(DispatchRanks { dispatch: d, ranks });
            }
            DispatchInfo::Signal(_) | DispatchInfo::TpcRelay | DispatchInfo::SignalAndRelay => {
                if dispatch_nodes(d).is_some() {
                    return Err(format!("non-work dispatch {d} reported nodes").into());
                }
            }
            other => return Err(format!("unexpected dispatch info {other:?} at {d}").into()),
        }
    }
    if covered.iter().any(|&c| !c) {
        return Err("dispatch map omitted steps".into());
    }
    Ok((out, total_workers))
}

pub(super) fn total_mme_wds(steps: &[Step]) -> u32 {
    steps.iter().map(|s| s.op.mme_wds()).sum()
}

pub(super) fn max_batch_wds(steps: &[Step]) -> [usize; 2] {
    let mut best = [0usize; 2];
    let mut cur = [0usize; 2];
    for step in steps {
        let (lane, w) = if step.op.is_tpc() {
            (1, 1)
        } else {
            (0, step.op.mme_wds() as usize)
        };
        if cur[lane] + w > MAX_BATCH {
            cur = [0, 0];
        }
        cur[lane] += w;
        best[lane] = best[lane].max(cur[lane]);
    }
    best
}

pub(super) fn verify_oracle_inputs_ready() -> Result<(Vec<u8>, Vec<u8>)> {
    oracle_inputs()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        arena::Arena,
        packets::{SyncPool, dag::Dag},
    };
    use g2cf_proto::crypto::sha384;

    const BASE: u64 = 0x1001_6000_5000_0000;
    const SM: u64 = 0x1000_007f_fc50_0000;

    fn mock_add() -> Authenticated<'static> {
        static TEXT: [u8; 32] = [0; 32];
        let mut spec = BF16_ADD;
        spec.text_sha384 = sha384(&TEXT);
        spec.authenticate(Kernel::binary(&TEXT).unwrap()).unwrap()
    }

    #[test]
    fn all_qualification_cases_compile_offline_and_reduce_credits() {
        let k = mock_add();
        let pool = SyncPool::new(SM, 512, 8, 640, 24).unwrap();
        let hbm = Arena::hbm(BASE + (64 << 20), 64 << 20).unwrap().backing();
        let sram = Arena::sram(48 << 20).unwrap().backing();
        let commands = Arena::hbm(BASE, 16 << 20).unwrap().backing();
        let code = Arena::hbm(BASE + (16 << 20), 65536).unwrap().backing();

        let b_oracle = hbm.subspan(0, B_EXACT_BYTES as u64).unwrap();
        let b_exact = hbm.subspan(16 << 20, B_EXACT_BYTES as u64).unwrap();
        let b_expand = hbm.subspan(32 << 20, B_EXPAND_BYTES as u64).unwrap();
        let b_fold = hbm.subspan(34 << 20, B_FOLD_BYTES as u64).unwrap();
        let b_id64 = hbm.subspan(35 << 20, B_ID64_BYTES as u64).unwrap();

        let scratch = sram.subspan(0, (NUM_SLOTS * SLOT_PITCH) as u64).unwrap();
        let multi_a = sram
            .subspan(2 << 20, (MULTI_A_BYTES + 2 * GUARD) as u64)
            .unwrap();
        let multi_bf16 = sram
            .subspan(3 << 20, (MULTI_BF16_BYTES + 2 * GUARD) as u64)
            .unwrap();
        let multi_fp32 = sram
            .subspan(4 << 20, (MULTI_FP32_BYTES + 2 * GUARD) as u64)
            .unwrap();
        let multi_tpc = sram
            .subspan(5 << 20, (MULTI_TPC_BYTES + 2 * GUARD) as u64)
            .unwrap();

        let owned = [hbm, sram, code];
        let (oracle_a, _) = verify_oracle_inputs_ready().unwrap();

        for &case in &Case::full_cases() {
            let steps = case.steps();
            if Case::smoke_cases().contains(&case) {
                let max_w = max_batch_wds(&steps);
                assert!(
                    max_w[0] <= SMOKE_MAX_PER_ENGINE && max_w[1] <= SMOKE_MAX_PER_ENGINE,
                    "smoke case {case:?} exceeded 8-WD bound: {max_w:?}"
                );
            }
            let _trial = build_trial_buffers(case, &steps, &oracle_a, 3).unwrap();
            let nodes = bind_nodes(
                &steps,
                scratch,
                multi_a,
                multi_bf16,
                multi_fp32,
                multi_tpc,
                b_oracle,
                b_exact,
                b_expand,
                b_fold,
                b_id64,
                |tensors, scalars, space, cache| {
                    Ok(k.launch(&owned, code, tensors, scalars, space, cache)?)
                },
            )
            .unwrap();
            let ctrl =
                Dag::new_pipelined_short(&nodes, &[hbm, sram], commands, &[(code, &k)], &pool)
                    .unwrap();
            let cand =
                Dag::new_reduction_pipeline(&nodes, &[hbm, sram], commands, &[(code, &k)], &pool)
                    .unwrap();
            assert_eq!(ctrl.stock_mme_wds(), total_mme_wds(&steps), "{case:?}");
            assert_eq!(cand.stock_mme_wds(), total_mme_wds(&steps), "{case:?}");
            assert!(
                cand.increments() < ctrl.increments(),
                "{case:?}: candidate credits {} should be strictly less than control {}",
                cand.increments(),
                ctrl.increments()
            );
            let (work, w_ctrl) = audit_dispatch_ranks(
                ctrl.dispatch_map().unwrap(),
                |d| ctrl.dispatch_nodes(d).map(|s| s.to_vec()),
                &steps,
            )
            .unwrap();
            if matches!(case, Case::ExactMixedChain(1)) {
                // Four worker groups plus two static submissions.
                assert_eq!((ctrl.increments(), work.len(), w_ctrl), (6, 4, 56));
                let trace = Arena::hbm(BASE + (20 << 20), (ctrl.worker_pages() * 4096) as u64)
                    .unwrap()
                    .backing();
                let (_, workers) = ctrl.worker_markers(trace).unwrap();
                assert_eq!(workers.len(), w_ctrl);
                assert_eq!(
                    work.iter().map(|r| r.dispatch).collect::<Vec<_>>(),
                    ctrl.dispatch_map()
                        .unwrap()
                        .iter()
                        .enumerate()
                        .filter_map(|(i, d)| matches!(d, DispatchInfo::Work { .. }).then_some(i))
                        .collect::<Vec<_>>()
                );
            }
            let (_, w_cand) = audit_dispatch_ranks(
                cand.dispatch_map().unwrap(),
                |d| cand.dispatch_nodes(d).map(|s| s.to_vec()),
                &steps,
            )
            .unwrap();
            assert!(w_cand <= w_ctrl, "{case:?}");
            let _ = cand.mme_static_program_bytes().unwrap();
            let mark_span = Arena::hbm(BASE + (18 << 20), (cand.marker_pages() * 4096) as u64)
                .unwrap()
                .backing();
            let marked = cand.marked(mark_span).unwrap();
            assert_eq!(marked.increments(), cand.increments());
            let q_span = Arena::hbm(BASE + (20 << 20), (cand.worker_pages() * 4096) as u64)
                .unwrap()
                .backing();
            let (_, slots) = cand.worker_markers(q_span).unwrap();
            assert_eq!(slots.len(), w_cand);
        }
    }

    #[test]
    fn exact_oracle_uses_both_k_halves_and_guards_fail_closed() {
        let a_row: Vec<i32> = (0..4096i32)
            .map(|k| {
                if k < 2048 {
                    33 + (k % 16)
                } else {
                    1 + (k % 16)
                }
            })
            .collect();
        let full = eval_b_exact_row(&a_row);
        let half0_only: Vec<i32> = (0..2048).map(|n| a_row[n]).collect();
        let half1_only: Vec<i32> = (0..2048)
            .map(|n| {
                let x1 = a_row[2048 + (n + 37) % 2048];
                if n % 2 == 0 { -x1 } else { x1 }
            })
            .collect();
        assert!(full.iter().zip(&half0_only).all(|(a, b)| a != b));
        assert!(full.iter().zip(&half1_only).all(|(a, b)| a != b));
        assert!(full.iter().all(|&v| exact_bf16_i32(v).is_ok()));

        let mut g = guarded(&[1, 2, 3, 4]);
        assert_eq!(guarded_body(&g, "ok").unwrap(), &[1, 2, 3, 4]);
        g[0] ^= 1;
        assert!(guarded_body(&g, "lead").is_err());
        g[0] ^= 1;
        *g.last_mut().unwrap() ^= 1;
        assert!(guarded_body(&g, "trail").is_err());
    }
}
