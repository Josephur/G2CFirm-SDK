// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room multi-card collectives (`AllGather`, `AllToAll`, `AllReduce`,
//! zero-host-roundtrip `MidStep AllReduce`) and PCIe P2P `dma-buf` transfers
//! for 2..=4 Gaudi 2 cards.
//!
//! Zero `libibverbs`, zero `libhbl`, zero `libSynapse`, zero `HCCL`.
//! Engine-agnostic and strictly fail-closed:
//! - Every NIC collective uses ONLY mutually connected internal scale-up ports.
//! - Every NIC hardware reduction enforces Gaudi 2's HBM-only RXE rule
//!   (Tier B `tests/common/nic_root.c:5852-5860`) and disjoint `in_buf`/`out_buf`.
//! - `N >= 3` AllReduce uses 2-phase Reduce-Scatter (in-flight HW reduction) +
//!   All-Gather (plain RDMA) for guaranteed 100% cross-rank bit-exactness.
//! - PCIe P2P `dma-buf` opens zero `/dev/infiniband` devices and zero NIC ARCs,
//!   enforces the first-128 MiB HBM exclusion, and tears down in strict LIFO order.

use super::nic_card::{
    LocalNicCard, MonitorArmConfig, NicCard, P2pStreamKind, PdmaP2pError, check_not_stopped,
    install_graceful_shutdown, load_verified_api, verify_wtd_environment,
};
use super::nic_wtd::{
    WtdFabric, WtdSendDesc, bf16_to_f32, deterministic_pattern, f32_to_bf16, validate_module_list,
};
use super::uverbs::{CardPortSnapshot, discover_cards_sysfs};
use crate::dmabuf;
use g2cf_proto::network::{
    topology::nic_qman_fence3_addr,
    wtd::{RED_BF16_ADD, RED_FP32_ADD, safe_hbm_pool},
};
use std::os::fd::AsFd;
use std::time::{Duration, Instant};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const DEFAULT_HBM_BYTES: u32 = 32 << 20;
const WIRE_TIMEOUT: Duration = Duration::from_secs(2);
const BENCH_ITERS: usize = 8;

const SOB_PHASE1: u32 = 0;
const SOB_RS_ARRIVAL: u32 = 1;
const SOB_AG_ARRIVAL: u32 = 2;
const SOB_PHASE2: u32 = 3;

/// Partition `total_bytes` into up to `ports` (`1..=3`) contiguous, non-empty
/// `(offset, len)` stripes, each aligned to `elem_align` bytes (`1`, `2`, or `4`).
pub fn plan_stripes(total_bytes: u32, ports: usize, elem_align: u32) -> Result<Vec<(u32, u32)>> {
    if total_bytes == 0
        || !(1..=3).contains(&ports)
        || !matches!(elem_align, 1 | 2 | 4)
        || !total_bytes.is_multiple_of(elem_align)
    {
        return Err(format!(
            "invalid stripe plan: total_bytes={total_bytes} ports={ports} elem_align={elem_align}"
        )
        .into());
    }
    let total_elems = total_bytes / elem_align;
    let active = ports.min(total_elems as usize);
    let base_elems = total_elems / active as u32;
    let rem_elems = total_elems % active as u32;
    let mut out = Vec::with_capacity(active);
    let mut off = 0u32;
    for p in 0..active {
        let elems = base_elems + u32::from((p as u32) < rem_elems);
        let len = elems * elem_align;
        out.push((off, len));
        off += len;
    }
    debug_assert_eq!(off, total_bytes);
    Ok(out)
}

fn median_us(samples: &mut [f64]) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn host_p2p_va_ok(va: u64, bytes: u64) -> bool {
    let Some(end) = va.checked_add(bytes) else {
        return false;
    };
    bytes > 0
        && va >= 0xfff0_0000_0000_0000
        && end <= 0xfff1_0000_0000_0000
        && (end <= 0xfff0_77ff_ffff_0000 || va >= 0xfff0_7800_0000_0000)
}

/// 2..=4-card 3-port striped `AllGather` across both HBM and direct 48 MiB on-die SRAM.
///
/// Every rank `i` broadcasts its shard `S_i` concurrently over all 3 mutual ports to every
/// peer `j != i`, verified bit-for-bit across all `N` ranks before timing `BENCH_ITERS` reps.
pub fn run_allgather(modules: &[u8], wtd_sha_override: Option<&str>) -> Result<()> {
    let mut fabric = WtdFabric::open(modules, wtd_sha_override)?;
    let n = fabric.cards.len();
    println!(
        "=== AllGather ({n} cards {:?}, 3-port striped WTD, median of {BENCH_ITERS}) ===",
        modules
    );

    let configs: [(&str, bool, &[u32]); 2] = [
        ("HBM", false, &[4096, 65536, 1 << 20, 4 << 20]),
        ("SRAM", true, &[4096, 65536, 1 << 20]),
    ];

    for (label, is_sram, shard_sizes) in configs {
        for &shard in shard_sizes {
            let total = shard * n as u32;
            let stripes = plan_stripes(shard, 3, 1)?;
            let mut expected = Vec::with_capacity(total as usize);
            let mut shards = Vec::with_capacity(n);
            for i in 0..n {
                let pat = deterministic_pattern(
                    shard as usize,
                    0x4100_0001 ^ (shard.wrapping_mul(17)) ^ ((i as u32) << 8) ^ u32::from(is_sram),
                );
                expected.extend_from_slice(&pat);
                shards.push(pat);
            }
            let base = |c: &NicCard| {
                if is_sram {
                    c.sram_va + (1 << 20)
                } else {
                    c.hbm_va + (1 << 20)
                }
            };
            // Poison entire gather buffer on every card, then upload each rank's own shard.
            for (i, card) in fabric.cards.iter_mut().enumerate() {
                let b = base(card);
                card.upload(b, &vec![0xa5u8 ^ (i as u8); total as usize])?;
                card.upload(b + u64::from(i as u32 * shard), &shards[i])?;
                card.clear_sob(SOB_RS_ARRIVAL)?;
            }

            let mut sends = Vec::with_capacity(n * (n - 1) * stripes.len());
            for i in 0..n {
                let src_base = base(&fabric.cards[i]) + u64::from(i as u32 * shard);
                for (j, dst_card) in fabric.cards.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    let dst_base = base(dst_card) + u64::from(i as u32 * shard);
                    for (sub, &(off, len)) in stripes.iter().enumerate() {
                        sends.push(WtdSendDesc {
                            src_idx: i,
                            dst_idx: j,
                            sub_nic: sub as u8,
                            local_addr: src_base + u64::from(off),
                            remote_addr: dst_base + u64::from(off),
                            bytes: len,
                            remote_sob_idx: SOB_RS_ARRIVAL,
                            reduction: 0,
                        });
                    }
                }
            }

            // Warmup + full bit-for-bit verification across ALL N ranks.
            let _ = fabric.execute_batch(&sends)?;
            for i in 0..n {
                let b = base(&fabric.cards[i]);
                let got = fabric.cards[i].download(b, total as usize)?;
                if got != expected {
                    let pos = expected.iter().zip(&got).position(|(a, b)| a != b);
                    return Err(format!(
                        "allgather {label} shard={shard} rank {i} (mod {}) mismatch at byte {pos:?}",
                        modules[i]
                    )
                    .into());
                }
            }

            let mut samples = Vec::with_capacity(BENCH_ITERS);
            for _ in 0..BENCH_ITERS {
                let dt = fabric.execute_batch(&sends)?;
                samples.push(dt.as_secs_f64() * 1e6);
            }
            let us = median_us(&mut samples);
            let algbw = (total as f64) / (us * 1e-6) / 1e9;
            let busbw = ((n - 1) as f64 * shard as f64) / (us * 1e-6) / 1e9;
            println!(
                "  AllGather {label:<4} shard={shard:>8}B total={total:>9}B: {us:>8.2} us  algbw={algbw:>6.2} GB/s  busbw={busbw:>6.2} GB/s  (exact)"
            );
        }
    }

    fabric.close_and_verify()?;
    println!("PASS allgather ({n} cards {:?})", modules);
    Ok(())
}

/// 2..=4-card 3-port striped `AllToAll` across both HBM and direct 48 MiB on-die SRAM.
///
/// Every rank `i` exchanges unique personalized block `B_{i,j}` with every peer `j != i`
/// concurrently across all 3 mutual ports, verified bit-for-bit on all `N` ranks.
pub fn run_alltoall(modules: &[u8], wtd_sha_override: Option<&str>) -> Result<()> {
    let mut fabric = WtdFabric::open(modules, wtd_sha_override)?;
    let n = fabric.cards.len();
    println!(
        "=== AllToAll ({n} cards {:?}, 3-port striped WTD, median of {BENCH_ITERS}) ===",
        modules
    );

    let configs: [(&str, bool, &[u32]); 2] = [
        ("HBM", false, &[4096, 65536, 1 << 20, 2 << 20]),
        ("SRAM", true, &[4096, 65536, 1 << 20]),
    ];

    for (label, is_sram, block_sizes) in configs {
        for &block in block_sizes {
            let total = block * n as u32;
            let stripes = plan_stripes(block, 3, 1)?;
            let src_region = |c: &NicCard| {
                if is_sram {
                    c.sram_va + (1 << 20)
                } else {
                    c.hbm_va + (1 << 20)
                }
            };
            let dst_region = |c: &NicCard| {
                if is_sram {
                    c.sram_va + (8 << 20)
                } else {
                    c.hbm_va + (12 << 20)
                }
            };

            let mut blocks = vec![vec![Vec::new(); n]; n];
            for (i, row) in blocks.iter_mut().enumerate() {
                for (j, slot) in row.iter_mut().enumerate() {
                    *slot = deterministic_pattern(
                        block as usize,
                        0x4200_0001
                            ^ block.wrapping_mul(31)
                            ^ ((i as u32) << 12)
                            ^ ((j as u32) << 4)
                            ^ u32::from(is_sram),
                    );
                }
            }
            for (i, row) in blocks.iter().enumerate() {
                let s_base = src_region(&fabric.cards[i]);
                let d_base = dst_region(&fabric.cards[i]);
                let mut send_buf = Vec::with_capacity(total as usize);
                for blk in row {
                    send_buf.extend_from_slice(blk);
                }
                fabric.cards[i].upload(s_base, &send_buf)?;
                fabric.cards[i].upload(d_base, &vec![0x5cu8 ^ (i as u8); total as usize])?;
                // Local self-block [i][i] sits in place.
                fabric.cards[i].upload(d_base + u64::from(i as u32 * block), &row[i])?;
                fabric.cards[i].clear_sob(SOB_RS_ARRIVAL)?;
            }

            let mut sends = Vec::with_capacity(n * (n - 1) * stripes.len());
            for i in 0..n {
                let s_base = src_region(&fabric.cards[i]);
                for (j, dst_card) in fabric.cards.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    let d_base = dst_region(dst_card);
                    for (sub, &(off, len)) in stripes.iter().enumerate() {
                        sends.push(WtdSendDesc {
                            src_idx: i,
                            dst_idx: j,
                            sub_nic: sub as u8,
                            local_addr: s_base + u64::from(j as u32 * block + off),
                            remote_addr: d_base + u64::from(i as u32 * block + off),
                            bytes: len,
                            remote_sob_idx: SOB_RS_ARRIVAL,
                            reduction: 0,
                        });
                    }
                }
            }

            let _ = fabric.execute_batch(&sends)?;
            for j in 0..n {
                let d_base = dst_region(&fabric.cards[j]);
                let got = fabric.cards[j].download(d_base, total as usize)?;
                for i in 0..n {
                    let slice = &got[(i * block as usize)..((i + 1) * block as usize)];
                    if slice != blocks[i][j].as_slice() {
                        let pos = blocks[i][j].iter().zip(slice).position(|(a, b)| a != b);
                        return Err(format!(
                            "alltoall {label} block={block} mod {} -> mod {} mismatch at byte {pos:?}",
                            modules[i], modules[j]
                        )
                        .into());
                    }
                }
            }

            let mut samples = Vec::with_capacity(BENCH_ITERS);
            for _ in 0..BENCH_ITERS {
                let dt = fabric.execute_batch(&sends)?;
                samples.push(dt.as_secs_f64() * 1e6);
            }
            let us = median_us(&mut samples);
            let busbw = ((n - 1) as f64 * block as f64) / (us * 1e-6) / 1e9;
            println!(
                "  AllToAll  {label:<4} block={block:>8}B per_rank_tx={:>9}B: {us:>8.2} us  busbw={busbw:>6.2} GB/s  (exact)",
                (n - 1) as u32 * block
            );
        }
    }

    fabric.close_and_verify()?;
    println!("PASS alltoall ({n} cards {:?})", modules);
    Ok(())
}

/// 2..=4-card HBM `AllReduce` using Gaudi 2 in-flight NIC hardware reduction
/// (`RED_FP32_ADD` and `RED_BF16_ADD`), strictly bit-exact across ALL ranks!
///
/// - `N == 2`: 1-hop symmetric 3-port striped HW-Reduce (`a + b == b + a`).
/// - `N >= 3`: 2-phase 3-port striped Reduce-Scatter (HW-Reduce into disjoint owner shards)
///   + All-Gather (plain RDMA) for deterministic 100% cross-rank bit-exactness.
pub fn run_allreduce(modules: &[u8], wtd_sha_override: Option<&str>) -> Result<()> {
    let mut fabric = WtdFabric::open(modules, wtd_sha_override)?;
    let n = fabric.cards.len();
    let mode_name = if n == 2 {
        "1-hop direct HW-reduce"
    } else {
        "2-phase RS(HW-reduce)+AG"
    };
    println!(
        "=== AllReduce ({n} cards {:?}, HBM-only, {mode_name}, 3-port striped, median of {BENCH_ITERS}) ===",
        modules
    );

    let per_rank_sizes: [u32; 4] = [4096, 65536, 512 << 10, 2 << 20];
    for (dtype_name, red_op, elem_bytes) in [
        ("FP32", RED_FP32_ADD, 4u32),
        ("BF16", RED_BF16_ADD, 2u32),
    ] {
        for &shard in &per_rank_sizes {
            let total = shard * n as u32;
            let total_elems = (total / elem_bytes) as usize;
            // Build exact-binary-fraction inputs so FP32/BF16 sums are clean and catch any missed rank.
            let mut inputs: Vec<Vec<u8>> = Vec::with_capacity(n);
            let mut ref_f64 = vec![0.0f64; total_elems];
            for rank in 0..n {
                let mut buf = Vec::with_capacity(total as usize);
                for (e, acc) in ref_f64.iter_mut().enumerate() {
                    // Small exact powers of 0.25 with rank-dependent sign/offset.
                    let raw = (((e + rank * 7) % 16) as i32 - 6) as f32 * 0.25
                        + (rank as f32 + 1.0) * 0.5;
                    if elem_bytes == 4 {
                        *acc += f64::from(raw);
                        buf.extend_from_slice(&raw.to_le_bytes());
                    } else {
                        let bf = f32_to_bf16(raw);
                        *acc += f64::from(bf16_to_f32(bf));
                        buf.extend_from_slice(&bf.to_le_bytes());
                    }
                }
                inputs.push(buf);
            }

            let in_off: u64 = 1 << 20;
            let out_off: u64 = 12 << 20;
            for i in 0..n {
                let in_va = fabric.cards[i].hbm_va + in_off;
                fabric.cards[i].upload(in_va, &inputs[i])?;
                fabric.cards[i].clear_sob(SOB_RS_ARRIVAL)?;
                fabric.cards[i].clear_sob(SOB_AG_ARRIVAL)?;
            }

            // Build send schedule once; `out_buf` is re-seeded cleanly before each trial.
            let (phase1_sends, phase2_sends) = if n == 2 {
                let stripes = plan_stripes(total, 3, elem_bytes)?;
                let mut p1 = Vec::with_capacity(2 * stripes.len());
                for (i, j) in [(0usize, 1usize), (1, 0)] {
                    let src = fabric.cards[i].hbm_va + in_off;
                    let dst = fabric.cards[j].hbm_va + out_off;
                    for (sub, &(off, len)) in stripes.iter().enumerate() {
                        p1.push(WtdSendDesc {
                            src_idx: i,
                            dst_idx: j,
                            sub_nic: sub as u8,
                            local_addr: src + u64::from(off),
                            remote_addr: dst + u64::from(off),
                            bytes: len,
                            remote_sob_idx: SOB_RS_ARRIVAL,
                            reduction: red_op,
                        });
                    }
                }
                (p1, Vec::new())
            } else {
                let stripes = plan_stripes(shard, 3, elem_bytes)?;
                let mut p1 = Vec::with_capacity(n * (n - 1) * stripes.len());
                let mut p2 = Vec::with_capacity(n * (n - 1) * stripes.len());
                for owner in 0..n {
                    let shard_off = u64::from(owner as u32 * shard);
                    for peer in 0..n {
                        if peer == owner {
                            continue;
                        }
                        let peer_in = fabric.cards[peer].hbm_va + in_off + shard_off;
                        let owner_out = fabric.cards[owner].hbm_va + out_off + shard_off;
                        let peer_out = fabric.cards[peer].hbm_va + out_off + shard_off;
                        for (sub, &(off, len)) in stripes.iter().enumerate() {
                            p1.push(WtdSendDesc {
                                src_idx: peer,
                                dst_idx: owner,
                                sub_nic: sub as u8,
                                local_addr: peer_in + u64::from(off),
                                remote_addr: owner_out + u64::from(off),
                                bytes: len,
                                remote_sob_idx: SOB_RS_ARRIVAL,
                                reduction: red_op,
                            });
                            p2.push(WtdSendDesc {
                                src_idx: owner,
                                dst_idx: peer,
                                sub_nic: sub as u8,
                                local_addr: owner_out + u64::from(off),
                                remote_addr: peer_out + u64::from(off),
                                bytes: len,
                                remote_sob_idx: SOB_AG_ARRIVAL,
                                reduction: 0,
                            });
                        }
                    }
                }
                (p1, p2)
            };

            let seed_outputs = |fab: &mut WtdFabric| -> Result<()> {
                for (i, inp) in inputs.iter().enumerate() {
                    let out_va = fab.cards[i].hbm_va + out_off;
                    if n == 2 {
                        fab.cards[i].upload(out_va, inp)?;
                    } else {
                        // Seed owner's own shard with its input; poison non-owned shards so
                        // Phase 2 All-Gather MUST overwrite every single byte.
                        let mut seeded = vec![0x7eu8; total as usize];
                        let s0 = i * shard as usize;
                        seeded[s0..s0 + shard as usize]
                            .copy_from_slice(&inp[s0..s0 + shard as usize]);
                        fab.cards[i].upload(out_va, &seeded)?;
                    }
                }
                Ok(())
            };

            // Warmup + FULL numerical & cross-rank bit-exactness verification!
            seed_outputs(&mut fabric)?;
            let _ = fabric.execute_batch(&phase1_sends)?;
            if !phase2_sends.is_empty() {
                let _ = fabric.execute_batch(&phase2_sends)?;
            }
            let mut rank_outputs = Vec::with_capacity(n);
            for card in &mut fabric.cards {
                let out_va = card.hbm_va + out_off;
                rank_outputs.push(card.download(out_va, total as usize)?);
            }
            // 1. Cross-rank bit-exactness: EVERY rank MUST have identical output bytes.
            for i in 1..n {
                if rank_outputs[i] != rank_outputs[0] {
                    let pos = rank_outputs[0]
                        .iter()
                        .zip(&rank_outputs[i])
                        .position(|(a, b)| a != b);
                    return Err(format!(
                        "allreduce {dtype_name} total={total} cross-rank divergence mod {} vs mod {} at byte {pos:?}",
                        modules[0], modules[i]
                    )
                    .into());
                }
            }
            // 2. Numerical match against exact FP64 sum on host.
            if elem_bytes == 4 {
                for (e, ch) in rank_outputs[0].chunks_exact(4).enumerate() {
                    let got = f32::from_le_bytes(ch.try_into().unwrap());
                    let want = ref_f64[e] as f32;
                    if (got - want).abs() > 1e-4 {
                        return Err(format!(
                            "allreduce FP32 total={total} elem {e} mismatch: got {got}, expected {want}"
                        )
                        .into());
                    }
                }
            } else {
                for (e, ch) in rank_outputs[0].chunks_exact(2).enumerate() {
                    let got = bf16_to_f32(u16::from_le_bytes(ch.try_into().unwrap()));
                    let want = bf16_to_f32(f32_to_bf16(ref_f64[e] as f32));
                    if (got - want).abs() > 0.25 {
                        return Err(format!(
                            "allreduce BF16 total={total} elem {e} mismatch: got {got}, expected {want}"
                        )
                        .into());
                    }
                }
            }

            // Timed iterations (re-seeding out_buf outside the measured NIC window).
            let mut samples = Vec::with_capacity(BENCH_ITERS);
            for _ in 0..BENCH_ITERS {
                seed_outputs(&mut fabric)?;
                let dt1 = fabric.execute_batch(&phase1_sends)?;
                let dt2 = if !phase2_sends.is_empty() {
                    fabric.execute_batch(&phase2_sends)?
                } else {
                    Duration::ZERO
                };
                samples.push((dt1 + dt2).as_secs_f64() * 1e6);
            }
            let us = median_us(&mut samples);
            let algbw = (total as f64) / (us * 1e-6) / 1e9;
            // Effective busbw: 2*(N-1)/N for RS+AG (N>=3), or 1.0*total for 1-hop 2-card HW-reduce.
            let bus_factor = if n == 2 {
                1.0
            } else {
                2.0 * (n - 1) as f64 / n as f64
            };
            let busbw = (total as f64 * bus_factor) / (us * 1e-6) / 1e9;
            println!(
                "  AllReduce {dtype_name} total={total:>9}B (shard={shard:>7}B): {us:>8.2} us  algbw={algbw:>6.2} GB/s  busbw={busbw:>6.2} GB/s  (cross-rank bit-exact)"
            );
        }
    }

    fabric.close_and_verify()?;
    println!("PASS allreduce ({n} cards {:?})", modules);
    Ok(())
}

/// Descriptor of one job queued onto a card's single FIFO `compute1` stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FifoComputeJob {
    pub name: &'static str,
    /// If `Some(sob)`, this job blocks on `CP_FENCE3` until `sob` reaches its monitor target.
    pub wait_fence3_sob: Option<u32>,
    /// Private SOB incremented by this job when it finishes.
    pub signals_sob: u32,
}

/// Detect single-stream FIFO head-of-line deadlocks BEFORE submitting to hardware.
///
/// `sob_edges` lists causal edges `(producer_sob, downstream_sob)` through SM2 monitors /
/// remote NIC arrivals (e.g. `SOB_PHASE1 -> SOB_RS_ARRIVAL -> SOB_AG_ARRIVAL`).
/// If any waiting job `jobs[k]` (`wait_fence3_sob == Some(req)`) transitively depends on
/// a job `jobs[m]` queued at `m >= k` on the **same** FIFO stream, `jobs[k]` blocks at
/// the head of the stream forever and `jobs[m]` can never run.
pub fn validate_fifo_compute_schedule(
    jobs: &[FifoComputeJob],
    sob_edges: &[(u32, u32)],
) -> Result<()> {
    for (k, waiter) in jobs.iter().enumerate() {
        let Some(req_sob) = waiter.wait_fence3_sob else {
            continue;
        };
        // Compute all SOBs reachable from every job at position `m >= k` (same or later in FIFO).
        for (m, later) in jobs.iter().enumerate().skip(k) {
            let mut reachable = std::collections::BTreeSet::new();
            let mut stack = vec![later.signals_sob];
            while let Some(cur) = stack.pop() {
                if reachable.insert(cur) {
                    for &(from, to) in sob_edges {
                        if from == cur && !reachable.contains(&to) {
                            stack.push(to);
                        }
                    }
                }
            }
            if reachable.contains(&req_sob) {
                return Err(format!(
                    "FIFO compute stream head-of-line deadlock: waiting job '{}' (index {k}, waits on SOB {req_sob}) is queued before its producer '{}' (index {m}, signals SOB {}) on the same stream",
                    waiter.name, later.name, later.signals_sob
                )
                .into());
            }
        }
    }
    Ok(())
}

/// Build the validated per-card `compute1` FIFO job order for `midstep-allreduce`:
/// Phase 1 (producer, `SOB_PHASE1`) MUST be queued BEFORE Phase 2 (waiter on `CP_FENCE3`).
fn midstep_allreduce_compute_schedule(n: usize) -> Result<Vec<FifoComputeJob>> {
    let phase2_sob = if n == 2 {
        SOB_RS_ARRIVAL
    } else {
        SOB_AG_ARRIVAL
    };
    let mut edges = vec![(SOB_PHASE1, SOB_RS_ARRIVAL)];
    if n >= 3 {
        edges.push((SOB_RS_ARRIVAL, SOB_AG_ARRIVAL));
    }
    let jobs = vec![
        FifoComputeJob {
            name: "Compute Phase 1",
            wait_fence3_sob: None,
            signals_sob: SOB_PHASE1,
        },
        FifoComputeJob {
            name: "Compute Phase 2",
            wait_fence3_sob: Some(phase2_sob),
            signals_sob: SOB_PHASE2,
        },
    ];
    validate_fifo_compute_schedule(&jobs, &edges)?;
    Ok(jobs)
}

/// Zero-host-round-trip symmetric multi-card `MidStep AllReduce` (FP32 HW-Reduce, HBM):
///
/// - `N == 2`: Compute Phase 1 -> SM2 -> Fenced NIC HW-Reduce (`sub_nic 0`) -> Remote SOB ->
///   5x SM2 -> Compute Phase 2 on BOTH cards simultaneously (0 host round-trips!).
/// - `N == 3 or 4` (Design B — disjoint sub-NIC ARCs, 0 host round-trips, <=11/24 monitors):
///   Compute Phase 1 -> SM2 (`0..N-1`) -> Fenced `sub_nic 0` Reduce-Scatter (`RED_FP32_ADD`) ->
///   Owner `SOB 1 >= N-1` -> SM2 (`N-1..2*(N-1)`) -> Fenced `sub_nic 1` All-Gather (plain RDMA) ->
///   Peer `SOB 2 >= N-1` -> 5x SM2 (`2*(N-1)..`) -> Compute Phase 2 on ALL `N` cards!
pub fn run_midstep_allreduce(modules: &[u8], wtd_sha_override: Option<&str>) -> Result<()> {
    let mut fabric = WtdFabric::open(modules, wtd_sha_override)?;
    let n = fabric.cards.len();
    let peers = (n - 1) as u32;
    let shard: u32 = 4096;
    let total = shard * n as u32;
    let total_elems = (total / 4) as usize;

    let phase1_src_off: u64 = 4096;
    let in_off: u64 = 1 << 20;
    let out_off: u64 = 2 << 20;
    let final_off: u64 = 3 << 20;

    let mut inputs = Vec::with_capacity(n);
    let mut ref_sum = vec![0.0f32; total_elems];
    for rank in 0..n {
        let mut buf = Vec::with_capacity(total as usize);
        for (e, acc) in ref_sum.iter_mut().enumerate() {
            let v = (((e + rank * 5) % 16) as i32 - 4) as f32 * 0.25 + (rank as f32 + 1.0);
            *acc += v;
            buf.extend_from_slice(&v.to_le_bytes());
        }
        inputs.push(buf);
    }

    // 1. Validate FIFO compute stream order BEFORE touching hardware, seed buffers, and arm monitors.
    let compute_schedule = midstep_allreduce_compute_schedule(n)?;
    debug_assert_eq!(compute_schedule.len(), 2);
    let edma_fences = NicCard::compute_edma_fence3_addrs();
    let mut armed_rs = Vec::new();
    let mut armed_ag = Vec::new();

    for i in 0..n {
        let p1_src = fabric.cards[i].hbm_va + phase1_src_off;
        let in_va = fabric.cards[i].hbm_va + in_off;
        let out_va = fabric.cards[i].hbm_va + out_off;
        let final_va = fabric.cards[i].hbm_va + final_off;

        fabric.cards[i].upload(p1_src, &inputs[i])?;
        fabric.cards[i].upload(in_va, &vec![0xeeu8; total as usize])?;
        if n == 2 {
            fabric.cards[i].upload(out_va, &inputs[i])?;
        } else {
            let mut seeded = vec![0x66u8; total as usize];
            let s0 = i * shard as usize;
            seeded[s0..s0 + shard as usize].copy_from_slice(&inputs[i][s0..s0 + shard as usize]);
            fabric.cards[i].upload(out_va, &seeded)?;
        }
        fabric.cards[i].upload(final_va, &vec![0x22u8; total as usize])?;
        fabric.cards[i].clear_all_sobs()?;

        let mut mon_idx = 0u32;
        // Monitors for Phase 1 completion (SOB 0 >= 5) -> sub_nic 0 NIC QMAN CP_FENCE3.
        // `retire_by_firing: false`: error teardown MUST disarm silently via MON_STATUS=0x200
        // without ever releasing a parked wire packet!
        for peer in 0..n {
            if peer == i {
                continue;
            }
            let hw_port = fabric.links.get(&(i, peer, 0)).unwrap().link.local_port;
            let nic_fence = nic_qman_fence3_addr(hw_port)
                .map_err(|e| format!("nic_qman_fence3_addr({hw_port}): {e:?}"))?;
            fabric.cards[i].arm_monitor(MonitorArmConfig {
                mon_idx,
                sob_idx: SOB_PHASE1,
                target: 5,
                dst_lbw64: nic_fence,
                payload_data: 1,
                retire_by_firing: false,
            })?;
            mon_idx += 1;
        }

        // For N >= 3: Monitors for RS completion (SOB 1 >= N-1) -> sub_nic 1 NIC QMAN CP_FENCE3.
        let phase2_sob = if n == 2 {
            SOB_RS_ARRIVAL
        } else {
            for peer in 0..n {
                if peer == i {
                    continue;
                }
                let hw_port = fabric.links.get(&(i, peer, 1)).unwrap().link.local_port;
                let nic_fence = nic_qman_fence3_addr(hw_port)
                    .map_err(|e| format!("nic_qman_fence3_addr({hw_port}): {e:?}"))?;
                fabric.cards[i].arm_monitor(MonitorArmConfig {
                    mon_idx,
                    sob_idx: SOB_RS_ARRIVAL,
                    target: peers,
                    dst_lbw64: nic_fence,
                    payload_data: 1,
                    retire_by_firing: false,
                })?;
                mon_idx += 1;
            }
            SOB_AG_ARRIVAL
        };

        // Monitors for final arrival SOB >= N-1 -> all 5 compute_edma CP_FENCE3.
        for &fence_addr in &edma_fences {
            fabric.cards[i].arm_monitor(MonitorArmConfig {
                mon_idx,
                sob_idx: phase2_sob,
                target: peers,
                dst_lbw64: fence_addr,
                payload_data: 1,
                retire_by_firing: true,
            })?;
            mon_idx += 1;
        }
    }

    // 2. Pre-arm ALL fenced NIC ARC WTD commands (still parked on NIC CP_FENCE3!).
    for i in 0..n {
        for peer in 0..n {
            if peer == i {
                continue;
            }
            if n == 2 {
                let src = fabric.cards[i].hbm_va + in_off;
                let dst = fabric.cards[peer].hbm_va + out_off;
                let seq = fabric.arm_fenced_write(
                    i,
                    peer,
                    0,
                    src,
                    dst,
                    total,
                    SOB_RS_ARRIVAL,
                    RED_FP32_ADD,
                )?;
                armed_rs.push((i, peer, seq));
            } else {
                // Phase 1 (sub_nic 0): send shard `peer` from `i.in_buf` -> `peer.out_buf` with RED_FP32_ADD.
                let rs_off = u64::from(peer as u32 * shard);
                let rs_src = fabric.cards[i].hbm_va + in_off + rs_off;
                let rs_dst = fabric.cards[peer].hbm_va + out_off + rs_off;
                let seq_rs = fabric.arm_fenced_write(
                    i,
                    peer,
                    0,
                    rs_src,
                    rs_dst,
                    shard,
                    SOB_RS_ARRIVAL,
                    RED_FP32_ADD,
                )?;
                armed_rs.push((i, peer, seq_rs));

                // Phase 2 (sub_nic 1): send finalized shard `i` from `i.out_buf` -> `peer.out_buf` (plain RDMA).
                let ag_off = u64::from(i as u32 * shard);
                let ag_src = fabric.cards[i].hbm_va + out_off + ag_off;
                let ag_dst = fabric.cards[peer].hbm_va + out_off + ag_off;
                let seq_ag = fabric.arm_fenced_write(
                    i,
                    peer,
                    1,
                    ag_src,
                    ag_dst,
                    shard,
                    SOB_AG_ARRIVAL,
                    0,
                )?;
                armed_ag.push((i, peer, seq_ag));
            }
        }
    }

    // Confirm no card fired prematurely before Compute Phase 1 starts.
    for (i, card) in fabric.cards.iter().enumerate() {
        if card.read_sob(SOB_RS_ARRIVAL)? != 0
            || card.read_sob(SOB_AG_ARRIVAL)? != 0
            || card.read_sob(SOB_PHASE2)? != 0
        {
            return Err(format!("midstep-allreduce rank {i} fired prematurely").into());
        }
    }

    // 3. Submit Compute Phase 1 (page 0) BEFORE Compute Phase 2 (page 1, fenced on CP_FENCE3)
    //    back-to-back on each card's FIFO `compute1` stream — ZERO host round-trips between
    //    Phase 1, NIC HW-Reduce, and Phase 2, and NO head-of-line deadlock!
    let start = Instant::now();
    let mut phase1_cgs = Vec::with_capacity(n);
    let mut phase2_cgs = Vec::with_capacity(n);
    for (i, card) in fabric.cards.iter_mut().enumerate() {
        let p1_src = card.hbm_va + phase1_src_off;
        let in_va = card.hbm_va + in_off;
        let out_va = card.hbm_va + out_off;
        let final_va = card.hbm_va + final_off;
        let cg1 = card.submit_compute_edma_step(0, false, Some((p1_src, in_va, total)), SOB_PHASE1)?;
        let cg2 = card.submit_compute_edma_step(1, true, Some((out_va, final_va, total)), SOB_PHASE2)?;
        debug_assert!(cg2 > cg1, "back-to-back compute1 targets must strictly increase");
        phase1_cgs.push((i, cg1));
        phase2_cgs.push(cg2);
    }

    for (i, &cg2) in phase2_cgs.iter().enumerate() {
        if !fabric.cards[i].wait_compute_cg(cg2, WIRE_TIMEOUT)? {
            return Err(format!(
                "midstep-allreduce rank {i} (mod {}) Compute Phase 2 timeout! sobs={:?}",
                modules[i],
                fabric.cards[i].read_all_sobs()
            )
            .into());
        }
    }
    let elapsed = start.elapsed();

    // 4. Drain all Phase 1 CGs, fenced WTDs, local ACK SOBs, and verify SOB counts.
    for (i, cg1) in phase1_cgs {
        if !fabric.cards[i].wait_compute_cg(cg1, WIRE_TIMEOUT)? {
            return Err(format!("midstep-allreduce rank {i} Phase 1 CG drain timeout").into());
        }
        let s1 = fabric.cards[i].read_sob(SOB_RS_ARRIVAL)?;
        let s3 = fabric.cards[i].read_sob(SOB_PHASE2)?;
        if s1 != peers || s3 != 5 {
            return Err(format!(
                "midstep-allreduce rank {i} unexpected SOBs: sob1={s1} (want {peers}), sob3={s3} (want 5)"
            )
            .into());
        }
        if n >= 3 {
            let s2 = fabric.cards[i].read_sob(SOB_AG_ARRIVAL)?;
            if s2 != peers {
                return Err(format!(
                    "midstep-allreduce rank {i} unexpected SOB2={s2} (want {peers})"
                )
                .into());
            }
        }
    }
    for (i, peer, seq) in armed_rs {
        fabric.wait_fenced_write(i, peer, 0, seq, WIRE_TIMEOUT)?;
        let ack = fabric.links.get(&(i, peer, 0)).unwrap().local_ack_sob_idx;
        fabric.cards[i].wait_sob(ack, 1, WIRE_TIMEOUT)?;
    }
    for (i, peer, seq) in armed_ag {
        fabric.wait_fenced_write(i, peer, 1, seq, WIRE_TIMEOUT)?;
        let ack = fabric.links.get(&(i, peer, 1)).unwrap().local_ack_sob_idx;
        fabric.cards[i].wait_sob(ack, 1, WIRE_TIMEOUT)?;
    }

    // 5. Verify ALL N cards' final Compute Phase 2 outputs are 100% cross-rank bit-exact & exact!
    let mut finals = Vec::with_capacity(n);
    for card in &mut fabric.cards {
        let final_va = card.hbm_va + final_off;
        finals.push(card.download(final_va, total as usize)?);
    }
    for i in 1..n {
        if finals[i] != finals[0] {
            let pos = finals[0].iter().zip(&finals[i]).position(|(a, b)| a != b);
            return Err(format!(
                "midstep-allreduce cross-rank divergence mod {} vs mod {} at byte {pos:?}",
                modules[0], modules[i]
            )
            .into());
        }
    }
    for (e, ch) in finals[0].chunks_exact(4).enumerate() {
        let got = f32::from_le_bytes(ch.try_into().unwrap());
        if (got - ref_sum[e]).abs() > 1e-4 {
            return Err(format!(
                "midstep-allreduce FP32 elem {e} mismatch: got {got}, expected {}",
                ref_sum[e]
            )
            .into());
        }
    }

    fabric.close_and_verify()?;
    println!(
        "PASS midstep-allreduce ({n} cards {:?}, total={total}B FP32): Compute Phase 1 -> NIC HW-Reduce{} -> Compute Phase 2 cross-rank bit-exact ({:.2} us, 0 host round-trips)",
        modules,
        if n >= 3 { " + AG" } else { "" },
        elapsed.as_secs_f64() * 1e6
    );
    Ok(())
}

const P2P_DMABUF_BYTES: u64 = 32 << 20;
const P2P_HBM_SIZES: [u32; 5] = [4096, 65536, 1 << 20, 4 << 20, 16 << 20];
const P2P_SRAM_SIZES: [u32; 4] = [4096, 65536, 1 << 20, 4 << 20];

/// Strictly validate imported peer `dma-buf` VA + length AND local owned HBM/SRAM
/// span BEFORE issuing any PCIe P2P PDMA transfer.
pub fn validate_p2p_copy_span(
    imp_base: u64,
    dmabuf_bytes: u64,
    peer_va: u64,
    local_span: (u64, u32),
    local_va: u64,
    copy_bytes: u32,
) -> Result<()> {
    if copy_bytes == 0 {
        return Err("P2P copy length must be nonzero".into());
    }
    if !host_p2p_va_ok(imp_base, dmabuf_bytes) {
        return Err(format!(
            "imported dmabuf base {imp_base:#018x}+{dmabuf_bytes:#x} outside Host PMMU aperture"
        )
        .into());
    }
    let len = u64::from(copy_bytes);
    let Some(imp_end) = imp_base.checked_add(dmabuf_bytes) else {
        return Err("imported dmabuf range overflow".into());
    };
    let Some(peer_end) = peer_va.checked_add(len) else {
        return Err("P2P peer span overflow".into());
    };
    if peer_va < imp_base || peer_end > imp_end {
        return Err(format!(
            "P2P peer span {peer_va:#018x}+{len:#x} outside imported dmabuf [{imp_base:#018x}, {imp_end:#018x})"
        )
        .into());
    }
    let Some(local_base_end) = local_span.0.checked_add(u64::from(local_span.1)) else {
        return Err("local span overflow".into());
    };
    let Some(local_end) = local_va.checked_add(len) else {
        return Err("P2P local span overflow".into());
    };
    if local_va < local_span.0 || local_end > local_base_end {
        return Err(format!(
            "P2P local span {local_va:#018x}+{len:#x} outside owned buffer [{:#018x}, {local_base_end:#018x})",
            local_span.0
        )
        .into());
    }
    Ok(())
}

/// Explicit, single-direction PCIe P2P `dma-buf` mode selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum P2pMode {
    /// Exactly ONE 4 KiB P2P READ in ONE direction (exporter `mods[0]` -> importer `mods[1]`).
    OneRead4K,
    /// P2P READs ONLY (HBM 4 KiB..16 MiB + SRAM 4 KiB..4 MiB), ONE direction.
    ReadOnly,
    /// P2P WRITEs ONLY (HBM 4 KiB..16 MiB), ONE direction (`mods[1]` -> `mods[0]`).
    WriteOnly,
}

impl P2pMode {
    pub fn cmd_name(self) -> &'static str {
        match self {
            Self::OneRead4K => "pcie-p2p-one",
            Self::ReadOnly => "pcie-p2p-read",
            Self::WriteOnly => "pcie-p2p-write",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum P2pCardRole {
    Exporter,
    Importer,
}

impl P2pCardRole {
    fn name(self) -> &'static str {
        match self {
            Self::Exporter => "exporter",
            Self::Importer => "importer",
        }
    }
}

struct P2pSessionMeta {
    exp_mod: u8,
    imp_mod: u8,
    exp_accel: u32,
    imp_accel: u32,
    exp_bdf: String,
    imp_bdf: String,
    imp_hbm_span: (u64, u32),
    imp_sram_span: (u64, u32),
    local_hbm_va: u64,
    local_sram_va: u64,
    dmabuf_bytes: u64,
}

struct PostSubmitHold {
    card: P2pCardRole,
    stream: P2pStreamKind,
    target: u64,
    reason: String,
}

/// Abstract backend for PCIe P2P `dma-buf` execution and teardown, shared between
/// live Gaudi 2 hardware and deterministic offline state-machine tests.
trait P2pBackend {
    type DmabufToken;

    fn meta(&self) -> &P2pSessionMeta;
    fn check_stopped(&self) -> Result<()>;

    fn alloc_and_map_exp(&mut self, bytes: u64) -> Result<(u64, u64)>;
    fn export_dmabuf(&mut self, exp_va: u64, bytes: u64) -> Result<Self::DmabufToken>;
    fn import_dmabuf(&mut self, token: &Self::DmabufToken, bytes: u64) -> Result<u64>;

    fn upload_exp_raw(&mut self, exp_va: u64, data: &[u8]) -> std::result::Result<(), PdmaP2pError>;
    fn download_exp_raw(
        &mut self,
        exp_va: u64,
        bytes: usize,
    ) -> std::result::Result<Vec<u8>, PdmaP2pError>;
    fn upload_imp(&mut self, dst_va: u64, data: &[u8]) -> std::result::Result<(), PdmaP2pError>;
    fn download_imp(
        &mut self,
        src_va: u64,
        bytes: usize,
    ) -> std::result::Result<Vec<u8>, PdmaP2pError>;

    fn pdma_read(
        &mut self,
        peer_va: u64,
        local_dst: u64,
        bytes: u32,
    ) -> std::result::Result<Duration, PdmaP2pError>;
    fn pdma_write(
        &mut self,
        local_src: u64,
        peer_va: u64,
        bytes: u32,
    ) -> std::result::Result<Duration, PdmaP2pError>;

    /// Read-only completion counter check on either exporter or importer (issues
    /// ZERO commands, ignores SIGTERM/SIGINT).
    fn poll_p2p_completion(
        &mut self,
        card: P2pCardRole,
        stream: P2pStreamKind,
        target: u64,
    ) -> std::result::Result<bool, String>;

    /// Sleep one 1-second tick during `HOLDING`. Live backend ALWAYS returns `true`
    /// (indefinite hold, ignoring SIGTERM/SIGINT, zero internal time limit until
    /// external operator decides). Offline tests return `false` only after exercising
    /// the desired hold ticks.
    fn hold_sleep_1s(&mut self, elapsed_secs: u64) -> bool;

    fn unmap_imp(&mut self, imp_va: u64) -> Result<()>;
    fn close_dmabuf(&mut self, token: Self::DmabufToken);
    fn unmap_and_free_exp(&mut self, exp_handle: u64, exp_va: u64) -> Result<()>;

    /// Clean close of both cards after normal/SIGTERM/mismatch/late-retire LIFO teardown
    /// (verifies 24-port IB non-interference).
    fn close_clean(&mut self) -> Result<()>;

    /// Fallback close if `unmap_imp` failed (NEVER frees exporter HBM before
    /// importer closes and detaches its `dma-buf`).
    fn close_after_imp_unmap_error(&mut self, token: Self::DmabufToken);
}

struct LiveP2pBackend {
    exp: Option<LocalNicCard>,
    imp: Option<LocalNicCard>,
    pre_snaps: Vec<(String, CardPortSnapshot)>,
    meta: P2pSessionMeta,
}

impl P2pBackend for LiveP2pBackend {
    type DmabufToken = std::os::fd::OwnedFd;

    fn meta(&self) -> &P2pSessionMeta {
        &self.meta
    }

    fn check_stopped(&self) -> Result<()> {
        check_not_stopped()
    }

    fn alloc_and_map_exp(&mut self, bytes: u64) -> Result<(u64, u64)> {
        let exp = self.exp.as_ref().ok_or("exporter closed")?;
        unsafe { dmabuf::alloc_and_map_hbm(exp.core_fd(), bytes) }
            .map_err(|e| format!("mod {} alloc_and_map_hbm failed: {e}", self.meta.exp_mod).into())
    }

    fn export_dmabuf(&mut self, exp_va: u64, bytes: u64) -> Result<Self::DmabufToken> {
        let exp = self.exp.as_ref().ok_or("exporter closed")?;
        unsafe { dmabuf::export(exp.core_fd(), exp_va, bytes, 0, bytes) }.map_err(|e| {
            format!(
                "mod {} HL_MEM_OP_EXPORT_DMABUF_FD failed: {e}",
                self.meta.exp_mod
            )
            .into()
        })
    }

    fn import_dmabuf(&mut self, token: &Self::DmabufToken, bytes: u64) -> Result<u64> {
        let imp = self.imp.as_ref().ok_or("importer closed")?;
        unsafe { dmabuf::import_hl(imp.core_fd(), token.as_fd(), bytes) }.map_err(|e| {
            format!(
                "mod {}({}) -> mod {}({}) HL_MEM_OP_REG_DMABUF_FD (op=99) failed: {e}",
                self.meta.exp_mod, self.meta.exp_bdf, self.meta.imp_mod, self.meta.imp_bdf
            )
            .into()
        })
    }

    fn upload_exp_raw(&mut self, exp_va: u64, data: &[u8]) -> std::result::Result<(), PdmaP2pError> {
        self.exp
            .as_mut()
            .ok_or_else(|| PdmaP2pError::PreSubmit("exporter closed".into()))?
            .upload_to_raw_hbm(exp_va, data)
    }

    fn download_exp_raw(
        &mut self,
        exp_va: u64,
        bytes: usize,
    ) -> std::result::Result<Vec<u8>, PdmaP2pError> {
        self.exp
            .as_mut()
            .ok_or_else(|| PdmaP2pError::PreSubmit("exporter closed".into()))?
            .download_from_raw_hbm(exp_va, bytes)
    }

    fn upload_imp(&mut self, dst_va: u64, data: &[u8]) -> std::result::Result<(), PdmaP2pError> {
        self.imp
            .as_mut()
            .ok_or_else(|| PdmaP2pError::PreSubmit("importer closed".into()))?
            .upload_p2p_owned(dst_va, data)
    }

    fn download_imp(
        &mut self,
        src_va: u64,
        bytes: usize,
    ) -> std::result::Result<Vec<u8>, PdmaP2pError> {
        self.imp
            .as_mut()
            .ok_or_else(|| PdmaP2pError::PreSubmit("importer closed".into()))?
            .download_p2p_owned(src_va, bytes)
    }

    fn pdma_read(
        &mut self,
        peer_va: u64,
        local_dst: u64,
        bytes: u32,
    ) -> std::result::Result<Duration, PdmaP2pError> {
        self.imp
            .as_mut()
            .ok_or_else(|| PdmaP2pError::PreSubmit("importer closed".into()))?
            .pdma_p2p_read(peer_va, local_dst, bytes)
    }

    fn pdma_write(
        &mut self,
        local_src: u64,
        peer_va: u64,
        bytes: u32,
    ) -> std::result::Result<Duration, PdmaP2pError> {
        self.imp
            .as_mut()
            .ok_or_else(|| PdmaP2pError::PreSubmit("importer closed".into()))?
            .pdma_p2p_write(local_src, peer_va, bytes)
    }

    fn poll_p2p_completion(
        &mut self,
        card: P2pCardRole,
        stream: P2pStreamKind,
        target: u64,
    ) -> std::result::Result<bool, String> {
        let target_card = match card {
            P2pCardRole::Exporter => self.exp.as_mut().ok_or_else(|| "exporter closed".to_owned())?,
            P2pCardRole::Importer => self.imp.as_mut().ok_or_else(|| "importer closed".to_owned())?,
        };
        target_card.poll_p2p_completion(stream, target)
    }

    fn hold_sleep_1s(&mut self, _elapsed_secs: u64) -> bool {
        // Indefinite hold: ignore SIGTERM/SIGINT, never exit, never close or unmap.
        std::thread::sleep(Duration::from_secs(1));
        true
    }

    fn unmap_imp(&mut self, imp_va: u64) -> Result<()> {
        let imp = self.imp.as_ref().ok_or("importer closed")?;
        unsafe { dmabuf::unmap_hl(imp.core_fd(), imp_va) }
            .map_err(|e| format!("mod {} unmap_hl failed: {e}", self.meta.imp_mod).into())
    }

    fn close_dmabuf(&mut self, token: Self::DmabufToken) {
        drop(token);
    }

    fn unmap_and_free_exp(&mut self, exp_handle: u64, exp_va: u64) -> Result<()> {
        let exp = self.exp.as_ref().ok_or("exporter closed")?;
        unsafe { dmabuf::unmap_and_free_hbm(exp.core_fd(), exp_handle, exp_va) }.map_err(|e| {
            format!(
                "mod {} unmap_and_free_hbm failed: {e}",
                self.meta.exp_mod
            )
            .into()
        })
    }

    fn close_clean(&mut self) -> Result<()> {
        // Close importer first, then exporter.
        self.imp = None;
        self.exp = None;
        for (name, before) in &self.pre_snaps {
            if !name.is_empty() && !before.ports.is_empty() {
                let after = CardPortSnapshot::read(name)?;
                CardPortSnapshot::verify_non_interference(before, &after, 0)?;
            }
        }
        Ok(())
    }

    fn close_after_imp_unmap_error(&mut self, token: Self::DmabufToken) {
        // Importer unmap failed: close importer FIRST so kernel detaches dma-buf,
        // THEN close dmabuf_fd, THEN close exporter (never unmap/free exporter while attached).
        self.imp = None;
        drop(token);
        self.exp = None;
    }
}

fn execute_p2p_session<B: P2pBackend>(mode: P2pMode, b: &mut B) -> Result<()> {
    let exp_mod = b.meta().exp_mod;
    let imp_mod = b.meta().imp_mod;
    let exp_bdf = b.meta().exp_bdf.clone();
    let imp_bdf = b.meta().imp_bdf.clone();
    let dmabuf_bytes = b.meta().dmabuf_bytes;
    let imp_hbm_span = b.meta().imp_hbm_span;
    let imp_sram_span = b.meta().imp_sram_span;
    let local_hbm = b.meta().local_hbm_va;
    let local_sram = b.meta().local_sram_va;

    let mode_desc = match mode {
        P2pMode::OneRead4K => "1x 4KiB READ only, single direction",
        P2pMode::ReadOnly => "READs only (HBM 4KiB..16MiB + SRAM 4KiB..4MiB), single direction",
        P2pMode::WriteOnly => "WRITEs only (HBM 4KiB..16MiB), single direction",
    };
    println!(
        "=== {} (exporter mod {exp_mod}({exp_bdf}), importer mod {imp_mod}({imp_bdf}), {mode_desc}, op=5 export + op=99 import, 0 NIC/uverbs) ===",
        mode.cmd_name()
    );

    b.check_stopped()?;

    // 1. Allocate & map 32 MiB HBM on exporter, enforce first-128 MiB guard.
    let (exp_handle, exp_va) = b.alloc_and_map_exp(dmabuf_bytes)?;
    if !safe_hbm_pool(exp_va as u32, (exp_va >> 32) as u32, dmabuf_bytes as u32) {
        let _ = b.unmap_and_free_exp(exp_handle, exp_va);
        let _ = b.close_clean();
        return Err(format!(
            "mod {exp_mod} exported HBM {exp_va:#018x}+{dmabuf_bytes:#x} violates first-128 MiB guard"
        )
        .into());
    }

    // 2. Export dma-buf FD from exporter.
    let dmabuf_token = match b.export_dmabuf(exp_va, dmabuf_bytes) {
        Ok(tok) => tok,
        Err(e) => {
            let _ = b.unmap_and_free_exp(exp_handle, exp_va);
            let _ = b.close_clean();
            return Err(e);
        }
    };

    // 3. Import dma-buf FD into importer Host PMMU VA space (op=99).
    let imp_va = match b.import_dmabuf(&dmabuf_token, dmabuf_bytes) {
        Ok(va) => va,
        Err(e) => {
            b.close_dmabuf(dmabuf_token);
            let _ = b.unmap_and_free_exp(exp_handle, exp_va);
            let _ = b.close_clean();
            return Err(e);
        }
    };

    // 4. Execute strictly the requested single-direction transfer(s).
    let mut post_submit_hold: Option<PostSubmitHold> = None;
    let body_res: Result<()> = (|| {
        if !host_p2p_va_ok(imp_va, dmabuf_bytes) {
            return Err(format!(
                "mod {imp_mod} imported dmabuf VA {imp_va:#018x} outside Host PMMU aperture"
            )
            .into());
        }
        match mode {
            P2pMode::OneRead4K | P2pMode::ReadOnly => println!(
                "--- P2P READ: exporter mod {exp_mod}({exp_bdf}) -> importer mod {imp_mod}({imp_bdf}): exp_va={exp_va:#018x} imp_va={imp_va:#018x} size={}MiB ---",
                dmabuf_bytes >> 20
            ),
            P2pMode::WriteOnly => println!(
                "--- P2P WRITE: importer mod {imp_mod}({imp_bdf}) -> exporter mod {exp_mod}({exp_bdf}): exp_va={exp_va:#018x} imp_va={imp_va:#018x} size={}MiB ---",
                dmabuf_bytes >> 20
            ),
        }

        let mut handle_pdma_err =
            |card: P2pCardRole, e: PdmaP2pError| -> Box<dyn std::error::Error> {
                match e {
                    PdmaP2pError::PostSubmit {
                        stream,
                        target,
                        reason,
                    } => {
                        post_submit_hold = Some(PostSubmitHold {
                            card,
                            stream,
                            target,
                            reason: reason.clone(),
                        });
                        reason.into()
                    }
                    PdmaP2pError::PreSubmit(msg) => msg.into(),
                }
            };

        match mode {
            P2pMode::OneRead4K => {
                let size = 4096u32;
                validate_p2p_copy_span(imp_va, dmabuf_bytes, imp_va, imp_hbm_span, local_hbm, size)?;
                b.check_stopped()?;
                let pat = deterministic_pattern(
                    size as usize,
                    0x5000_0001 ^ size ^ ((exp_mod as u32) << 8) ^ (imp_mod as u32),
                );
                b.upload_exp_raw(exp_va, &pat)
                    .map_err(|e| handle_pdma_err(P2pCardRole::Exporter, e))?;
                b.upload_imp(local_hbm, &vec![0x33u8; size as usize])
                    .map_err(|e| handle_pdma_err(P2pCardRole::Importer, e))?;
                b.check_stopped()?;
                let dt = b
                    .pdma_read(imp_va, local_hbm, size)
                    .map_err(|e| handle_pdma_err(P2pCardRole::Importer, e))?;
                let got = b
                    .download_imp(local_hbm, size as usize)
                    .map_err(|e| handle_pdma_err(P2pCardRole::Importer, e))?;
                if got != pat {
                    let pos = pat.iter().zip(&got).position(|(a, b)| a != b);
                    return Err(format!(
                        "P2P Read 4KiB single-shot mod {exp_mod}->mod {imp_mod} mismatch at byte {pos:?}"
                    )
                    .into());
                }
                let us = dt.as_secs_f64() * 1e6;
                let gbps = (size as f64) / (us * 1e-6) / 1e9;
                println!(
                    "  P2P_READ  HBM->HBM  {:>8}B (1x single-shot): {us:>8.2} us  ({gbps:>6.2} GB/s)  exact",
                    size
                );
            }
            P2pMode::ReadOnly => {
                // HBM -> HBM reads (4 KiB .. 16 MiB)
                for &size in &P2P_HBM_SIZES {
                    validate_p2p_copy_span(
                        imp_va,
                        dmabuf_bytes,
                        imp_va,
                        imp_hbm_span,
                        local_hbm,
                        size,
                    )?;
                    b.check_stopped()?;
                    let pat = deterministic_pattern(
                        size as usize,
                        0x5100_0001 ^ size ^ ((exp_mod as u32) << 8) ^ (imp_mod as u32),
                    );
                    b.upload_exp_raw(exp_va, &pat)
                        .map_err(|e| handle_pdma_err(P2pCardRole::Exporter, e))?;
                    b.upload_imp(local_hbm, &vec![0x33u8; size as usize])
                        .map_err(|e| handle_pdma_err(P2pCardRole::Importer, e))?;
                    b.check_stopped()?;
                    b.pdma_read(imp_va, local_hbm, size)
                        .map_err(|e| handle_pdma_err(P2pCardRole::Importer, e))?;
                    let got = b
                        .download_imp(local_hbm, size as usize)
                        .map_err(|e| handle_pdma_err(P2pCardRole::Importer, e))?;
                    if got != pat {
                        let pos = pat.iter().zip(&got).position(|(a, b)| a != b);
                        return Err(format!(
                            "P2P Read HBM->HBM mod {exp_mod}->mod {imp_mod} size={size} mismatch at byte {pos:?}"
                        )
                        .into());
                    }
                    let mut samples = Vec::with_capacity(BENCH_ITERS);
                    for _ in 0..BENCH_ITERS {
                        validate_p2p_copy_span(
                            imp_va,
                            dmabuf_bytes,
                            imp_va,
                            imp_hbm_span,
                            local_hbm,
                            size,
                        )?;
                        b.check_stopped()?;
                        let dt = b
                            .pdma_read(imp_va, local_hbm, size)
                            .map_err(|e| handle_pdma_err(P2pCardRole::Importer, e))?;
                        samples.push(dt.as_secs_f64() * 1e6);
                    }
                    let us = median_us(&mut samples);
                    let gbps = (size as f64) / (us * 1e-6) / 1e9;
                    println!(
                        "  P2P_READ  HBM->HBM  {:>8}B: {us:>8.2} us  ({gbps:>6.2} GB/s)  exact",
                        size
                    );
                }

                // HBM -> SRAM reads (4 KiB .. 4 MiB)
                for &size in &P2P_SRAM_SIZES {
                    validate_p2p_copy_span(
                        imp_va,
                        dmabuf_bytes,
                        imp_va,
                        imp_sram_span,
                        local_sram,
                        size,
                    )?;
                    b.check_stopped()?;
                    let pat = deterministic_pattern(
                        size as usize,
                        0x5300_0005 ^ size ^ ((exp_mod as u32) << 8) ^ (imp_mod as u32),
                    );
                    b.upload_exp_raw(exp_va, &pat)
                        .map_err(|e| handle_pdma_err(P2pCardRole::Exporter, e))?;
                    b.upload_imp(local_sram, &vec![0x55u8; size as usize])
                        .map_err(|e| handle_pdma_err(P2pCardRole::Importer, e))?;
                    b.check_stopped()?;
                    b.pdma_read(imp_va, local_sram, size)
                        .map_err(|e| handle_pdma_err(P2pCardRole::Importer, e))?;
                    let got = b
                        .download_imp(local_sram, size as usize)
                        .map_err(|e| handle_pdma_err(P2pCardRole::Importer, e))?;
                    if got != pat {
                        let pos = pat.iter().zip(&got).position(|(a, b)| a != b);
                        return Err(format!(
                            "P2P Read HBM->SRAM mod {exp_mod}->mod {imp_mod} size={size} mismatch at byte {pos:?}"
                        )
                        .into());
                    }
                    let mut samples = Vec::with_capacity(BENCH_ITERS);
                    for _ in 0..BENCH_ITERS {
                        validate_p2p_copy_span(
                            imp_va,
                            dmabuf_bytes,
                            imp_va,
                            imp_sram_span,
                            local_sram,
                            size,
                        )?;
                        b.check_stopped()?;
                        let dt = b
                            .pdma_read(imp_va, local_sram, size)
                            .map_err(|e| handle_pdma_err(P2pCardRole::Importer, e))?;
                        samples.push(dt.as_secs_f64() * 1e6);
                    }
                    let us = median_us(&mut samples);
                    let gbps = (size as f64) / (us * 1e-6) / 1e9;
                    println!(
                        "  P2P_READ  HBM->SRAM {:>8}B: {us:>8.2} us  ({gbps:>6.2} GB/s)  exact",
                        size
                    );
                }
            }
            P2pMode::WriteOnly => {
                // HBM -> HBM writes (4 KiB .. 16 MiB)
                for &size in &P2P_HBM_SIZES {
                    validate_p2p_copy_span(
                        imp_va,
                        dmabuf_bytes,
                        imp_va,
                        imp_hbm_span,
                        local_hbm,
                        size,
                    )?;
                    b.check_stopped()?;
                    let pat = deterministic_pattern(
                        size as usize,
                        0x5200_0003 ^ size ^ ((imp_mod as u32) << 8) ^ (exp_mod as u32),
                    );
                    b.upload_imp(local_hbm, &pat)
                        .map_err(|e| handle_pdma_err(P2pCardRole::Importer, e))?;
                    b.upload_exp_raw(exp_va, &vec![0x44u8; size as usize])
                        .map_err(|e| handle_pdma_err(P2pCardRole::Exporter, e))?;
                    b.check_stopped()?;
                    b.pdma_write(local_hbm, imp_va, size)
                        .map_err(|e| handle_pdma_err(P2pCardRole::Importer, e))?;
                    let got = b
                        .download_exp_raw(exp_va, size as usize)
                        .map_err(|e| handle_pdma_err(P2pCardRole::Exporter, e))?;
                    if got != pat {
                        let pos = pat.iter().zip(&got).position(|(a, b)| a != b);
                        return Err(format!(
                            "P2P Write HBM->HBM mod {imp_mod}->mod {exp_mod} size={size} mismatch at byte {pos:?}"
                        )
                        .into());
                    }
                    let mut samples = Vec::with_capacity(BENCH_ITERS);
                    for _ in 0..BENCH_ITERS {
                        validate_p2p_copy_span(
                            imp_va,
                            dmabuf_bytes,
                            imp_va,
                            imp_hbm_span,
                            local_hbm,
                            size,
                        )?;
                        b.check_stopped()?;
                        let dt = b
                            .pdma_write(local_hbm, imp_va, size)
                            .map_err(|e| handle_pdma_err(P2pCardRole::Importer, e))?;
                        samples.push(dt.as_secs_f64() * 1e6);
                    }
                    let us = median_us(&mut samples);
                    let gbps = (size as f64) / (us * 1e-6) / 1e9;
                    println!(
                        "  P2P_WRITE HBM->HBM  {:>8}B: {us:>8.2} us  ({gbps:>6.2} GB/s)  exact",
                        size
                    );
                }
            }
        }
        Ok(())
    })();

    // 5. Teardown:
    //    - On ANY error at or after `scal_stream_submit` on EITHER card (P2P read/write
    //      OR surrounding host staging copies upload_exp_raw / download_exp_raw /
    //      upload_imp / download_imp): DO NOT close, DO NOT unmap, DO NOT free,
    //      DO NOT exit on SIGTERM/SIGINT. Hold everything open & pinned while
    //      reading ONLY the completion counter on the stuck card+stream 1/s:
    //        * If the copy retires late: run normal LIFO teardown and exit non-zero.
    //        * Otherwise: hold indefinitely until an external operator decides.
    //    - Otherwise (all submitted DMA confirmed retired or 0 DMA submitted):
    //      strict LIFO unmap_imp -> close(dmabuf) -> free_exp -> close_clean.
    let mut late_retire_err: Option<String> = None;
    if let Some(hold) = post_submit_hold {
        use std::io::Write;
        let pid = std::process::id();
        let (hold_mod, hold_bdf, hold_accel) = match hold.card {
            P2pCardRole::Exporter => (exp_mod, exp_bdf.as_str(), b.meta().exp_accel),
            P2pCardRole::Importer => (imp_mod, imp_bdf.as_str(), b.meta().imp_accel),
        };
        let hold_line = format!(
            "HOLDING pid={pid} card=mod{hold_mod}({hold_bdf}) accel=accel{hold_accel} role={} stream={} target={} reason={}; mappings pinned (0 unmap, 0 free, 0 new cmds); SIGTERM/SIGINT ignored; polling completion counter 1/s",
            hold.card.name(),
            hold.stream.name(),
            hold.target,
            hold.reason
        );
        println!("{hold_line}");
        eprintln!("{hold_line}");
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();

        let mut elapsed_secs: u64 = 0;
        loop {
            // Poll ONLY the read-only completion counter on the stuck card+stream.
            // Never call `check_stopped()`!
            if let Ok(true) = b.poll_p2p_completion(hold.card, hold.stream, hold.target) {
                let msg = format!(
                    "RETIRED_LATE pid={pid} card=mod{hold_mod}({hold_bdf}) accel=accel{hold_accel} role={} stream={} after {elapsed_secs}s (target={}); running normal LIFO teardown and exiting non-zero",
                    hold.card.name(),
                    hold.stream.name(),
                    hold.target
                );
                println!("{msg}");
                eprintln!("{msg}");
                let _ = std::io::stdout().flush();
                let _ = std::io::stderr().flush();
                late_retire_err = Some(format!(
                    "retired late after {elapsed_secs}s on mod{hold_mod}(accel{hold_accel}, {}): {}",
                    hold.stream.name(),
                    hold.reason
                ));
                break;
            }
            elapsed_secs += 1;
            if !b.hold_sleep_1s(elapsed_secs) {
                // Only reachable in offline unit tests (live backend always returns `true`).
                // Return WITHOUT touching unmap_imp, close_dmabuf, free_exp, or close_clean!
                return Err(format!(
                    "HOLDING pid={pid} card=mod{hold_mod}({hold_bdf}) accel=accel{hold_accel} role={} stream={} unretired after {elapsed_secs}s: {}",
                    hold.card.name(),
                    hold.stream.name(),
                    hold.reason
                )
                .into());
            }
            if elapsed_secs.is_multiple_of(10) {
                eprintln!(
                    "HOLDING pid={pid} card=mod{hold_mod}({hold_bdf}) accel=accel{hold_accel} role={} stream={} elapsed={elapsed_secs}s target={} still_pending=true",
                    hold.card.name(),
                    hold.stream.name(),
                    hold.target
                );
                let _ = std::io::stderr().flush();
            }
        }
    }

    let unmap_imp = b.unmap_imp(imp_va);
    if let Err(e) = unmap_imp {
        b.close_after_imp_unmap_error(dmabuf_token);
        return Err(e);
    }
    b.close_dmabuf(dmabuf_token);
    let unmap_exp = b.unmap_and_free_exp(exp_handle, exp_va);
    let close_res = b.close_clean();

    if let Some(late_msg) = late_retire_err {
        unmap_exp?;
        close_res?;
        return Err(late_msg.into());
    }
    body_res?;
    unmap_exp?;
    close_res?;

    match mode {
        P2pMode::OneRead4K => println!(
            "PASS pcie-p2p-one (exporter mod {exp_mod}({exp_bdf}) -> importer mod {imp_mod}({imp_bdf})): 1x 4096B P2P Read exact, 0 link devices opened, 24 IB ports unchanged"
        ),
        P2pMode::ReadOnly => println!(
            "PASS pcie-p2p-read (exporter mod {exp_mod}({exp_bdf}) -> importer mod {imp_mod}({imp_bdf})): P2P Read HBM(4KiB..16MiB)+SRAM(4KiB..4MiB) exact, 0 link devices opened, 24 IB ports unchanged"
        ),
        P2pMode::WriteOnly => println!(
            "PASS pcie-p2p-write (importer mod {imp_mod}({imp_bdf}) -> exporter mod {exp_mod}({exp_bdf})): P2P Write HBM(4KiB..16MiB) exact, 0 link devices opened, 24 IB ports unchanged"
        ),
    }
    Ok(())
}

/// Zero-`/dev/infiniband`, zero-NIC-ARC PCIe P2P `dma-buf` single-direction runner.
///
/// Strictly requires exactly 2 distinct modules `[exporter_mod, importer_mod]` and an
/// explicit [`P2pMode`] (`OneRead4K`, `ReadOnly`, or `WriteOnly`).
pub fn run_pcie_p2p_mode(
    modules: &[u8],
    mode: P2pMode,
    wtd_sha_override: Option<&str>,
) -> Result<()> {
    install_graceful_shutdown();
    check_not_stopped()?;
    if modules.len() != 2 {
        return Err(format!(
            "{} requires exactly 2 modules (--modules EXP,IMP), got {:?}",
            mode.cmd_name(),
            modules
        )
        .into());
    }
    validate_module_list(modules)?;
    verify_wtd_environment(wtd_sha_override)?;
    let api = load_verified_api()?;
    let sysfs_all = discover_cards_sysfs()?;

    let mut opened = Vec::with_capacity(2);
    let mut pre_snaps = Vec::with_capacity(2);
    for &m in modules {
        let sysfs = sysfs_all
            .get(&m)
            .ok_or_else(|| format!("module_id {m} not visible in /sys/class/accel"))?
            .clone();
        println!(
            "  DISCOVER mod {}: /dev/accel/accel{} pci={} ib={} (0 link devices opened)",
            sysfs.module_id,
            sysfs.accel_index,
            sysfs.pci_bdf,
            if sysfs.ib_name.is_empty() {
                "<none>"
            } else {
                &sysfs.ib_name
            },
        );
        let card = LocalNicCard::open_compute_only(api.clone(), sysfs, DEFAULT_HBM_BYTES)?;
        pre_snaps.push((card.sysfs.ib_name.clone(), card.pre_snapshot.clone()));
        opened.push(card);
    }

    let mut it = opened.into_iter();
    let exp = it.next().unwrap();
    let imp = it.next().unwrap();
    let meta = P2pSessionMeta {
        exp_mod: exp.module_id,
        imp_mod: imp.module_id,
        exp_accel: exp.sysfs.accel_index,
        imp_accel: imp.sysfs.accel_index,
        exp_bdf: exp.sysfs.pci_bdf.clone(),
        imp_bdf: imp.sysfs.pci_bdf.clone(),
        imp_hbm_span: (imp.hbm_va, imp.hbm_bytes),
        imp_sram_span: (imp.sram_va, imp.sram_bytes),
        local_hbm_va: imp.hbm_va + (1 << 20),
        local_sram_va: imp.sram_va + (1 << 20),
        dmabuf_bytes: P2P_DMABUF_BYTES,
    };
    let mut backend = LiveP2pBackend {
        exp: Some(exp),
        imp: Some(imp),
        pre_snaps,
        meta,
    };
    execute_p2p_session(mode, &mut backend)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_stripes_partitions_exact_and_respects_alignment() {
        // Exact 3-port split across raw bytes, BF16 (2 B), and FP32 (4 B).
        for &(total, ports, align) in &[
            (64u32, 3usize, 1u32),
            (64, 3, 4),
            (4096, 3, 4),
            (4096, 3, 2),
            (4096, 3, 1),
            (12 << 20, 3, 4),
            (8, 3, 4), // only 2 elements -> uses 2 active ports!
            (4, 3, 4), // only 1 element -> uses 1 active port!
            (100, 2, 2),
            (1024, 1, 4),
        ] {
            let s = plan_stripes(total, ports, align).unwrap();
            assert!(!s.is_empty() && s.len() <= ports);
            let mut cur = 0u32;
            for &(off, len) in &s {
                assert_eq!(off, cur);
                assert!(len > 0);
                assert_eq!(off % align, 0);
                assert_eq!(len % align, 0);
                cur += len;
            }
            assert_eq!(cur, total);
        }

        // Reject invalid inputs.
        assert!(plan_stripes(0, 3, 1).is_err());
        assert!(plan_stripes(64, 0, 1).is_err());
        assert!(plan_stripes(64, 4, 1).is_err());
        assert!(plan_stripes(64, 3, 3).is_err());
        assert!(plan_stripes(62, 3, 4).is_err());
        assert!(plan_stripes(63, 3, 2).is_err());
    }

    #[test]
    fn host_p2p_va_validator_matches_gaudi2_pmmu_host_space() {
        assert!(host_p2p_va_ok(0xfff0_0000_0000_0000, 32 << 20));
        assert!(host_p2p_va_ok(0xfff0_8000_0000_0000, 32 << 20));
        // Reject zero, HBM VA, virtual MSI-X hole, and overflow.
        assert!(!host_p2p_va_ok(0, 4096));
        assert!(!host_p2p_va_ok(0x1001_6001_0000_0000, 4096));
        assert!(!host_p2p_va_ok(0xfff0_77ff_ffff_0000, 4096));
        assert!(!host_p2p_va_ok(0xfff0_ffff_ffff_f000, 8192));
    }

    #[test]
    fn midstep_allreduce_resource_budget_fits_in_16_sobs_and_24_monitors_up_to_4_cards() {
        for n in 2u32..=4 {
            let peers = n - 1;
            let local_ack_sobs = peers * 3; // 3 links per peer
            let total_sobs = 4 + local_ack_sobs; // SOB 0..3 + local_ack_sob
            assert!(
                total_sobs <= 16,
                "N={n} needs {total_sobs} SOBs (> 16 private SOBs)"
            );
            let rs_mons = peers;
            let ag_mons = if n == 2 { 0 } else { peers };
            let edma_mons = 5;
            let total_mons = rs_mons + ag_mons + edma_mons;
            assert!(
                total_mons <= 24,
                "N={n} needs {total_mons} monitors (> 24 private monitors)"
            );
        }
    }

    #[test]
    fn midstep_allreduce_fifo_schedule_catches_wait_before_producer_and_accepts_fixed_order() {
        // Reproduce the exact Stage 5 deadlock on both N=2 (1-hop) and N=3/4 (RS+AG):
        // putting waiting Compute Phase 2 ahead of Compute Phase 1 on the same FIFO stream
        // MUST fail validation!
        let broken_n2 = [
            FifoComputeJob {
                name: "Compute Phase 2",
                wait_fence3_sob: Some(SOB_RS_ARRIVAL),
                signals_sob: SOB_PHASE2,
            },
            FifoComputeJob {
                name: "Compute Phase 1",
                wait_fence3_sob: None,
                signals_sob: SOB_PHASE1,
            },
        ];
        let err2 = validate_fifo_compute_schedule(&broken_n2, &[(SOB_PHASE1, SOB_RS_ARRIVAL)])
            .unwrap_err();
        assert!(err2.to_string().contains("head-of-line deadlock"));

        let broken_n3 = [
            FifoComputeJob {
                name: "Compute Phase 2",
                wait_fence3_sob: Some(SOB_AG_ARRIVAL),
                signals_sob: SOB_PHASE2,
            },
            FifoComputeJob {
                name: "Compute Phase 1",
                wait_fence3_sob: None,
                signals_sob: SOB_PHASE1,
            },
        ];
        let err3 = validate_fifo_compute_schedule(
            &broken_n3,
            &[(SOB_PHASE1, SOB_RS_ARRIVAL), (SOB_RS_ARRIVAL, SOB_AG_ARRIVAL)],
        )
        .unwrap_err();
        assert!(err3.to_string().contains("head-of-line deadlock"));

        // Fixed order (Phase 1 BEFORE Phase 2 back-to-back) MUST pass for N=2, 3, 4!
        for n in 2..=4 {
            let sched = midstep_allreduce_compute_schedule(n).unwrap();
            assert_eq!(sched[0].name, "Compute Phase 1");
            assert_eq!(sched[0].wait_fence3_sob, None);
            assert_eq!(sched[1].name, "Compute Phase 2");
            assert!(sched[1].wait_fence3_sob.is_some());
        }
    }

    // ---------- Offline PCIe P2P state-machine & safety tests ----------

    #[derive(Clone)]
    enum InjectedPdmaErr {
        PreSubmit(&'static str),
        PostSubmit(&'static str),
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum StagingOp {
        UploadExpRaw,
        DownloadExpRaw,
        UploadImp,
        DownloadImp,
    }

    struct MockP2p {
        meta: P2pSessionMeta,
        exp_va: u64,
        imp_va: u64,
        exp_buf: Vec<u8>,
        imp_hbm_buf: Vec<u8>,
        imp_sram_buf: Vec<u8>,
        events: Vec<String>,
        reads: Vec<(u64, u64, u32)>,
        writes: Vec<(u64, u64, u32)>,
        inject_err_on_op: Option<(usize, InjectedPdmaErr)>,
        inject_staging_err: Option<(StagingOp, InjectedPdmaErr)>,
        stop_after_ops: Option<usize>,
        /// Simulated completion-counter polls during `HOLDING`:
        /// if `Some(k)`, returns `Ok(true)` on the `k`-th poll (late retirement).
        retire_late_on_poll: Option<usize>,
        /// Inject a read-only poll error on a specific hold poll (must NOT abort hold!).
        poll_err_on_poll: Option<usize>,
        /// Max hold sleep ticks before unit test exits loop (live backend holds forever).
        max_hold_ticks: u64,
        /// Simulate SIGTERM arriving on a specific hold tick (must NOT end hold!).
        sigterm_on_hold_tick: Option<u64>,
        sigterm_pending: std::cell::Cell<bool>,
        in_hold: bool,
        check_stopped_called_in_hold: std::cell::Cell<bool>,
        hold_polls: usize,
        hold_ticks: u64,
        last_hold_poll: Option<(P2pCardRole, P2pStreamKind, u64)>,
        fail_unmap_imp: bool,
        op_count: usize,
    }

    impl MockP2p {
        fn new() -> Self {
            let imp_hbm_base = 0x1001_6001_6000_0000u64;
            let imp_sram_base = 0x1000_ffff_fd00_0000u64;
            Self {
                meta: P2pSessionMeta {
                    exp_mod: 5,
                    imp_mod: 4,
                    exp_accel: 1,
                    imp_accel: 7,
                    exp_bdf: "0000:01:00.0".into(),
                    imp_bdf: "0000:02:00.0".into(),
                    imp_hbm_span: (imp_hbm_base, 32 << 20),
                    imp_sram_span: (imp_sram_base, 48 << 20),
                    local_hbm_va: imp_hbm_base + (1 << 20),
                    local_sram_va: imp_sram_base + (1 << 20),
                    dmabuf_bytes: 32 << 20,
                },
                exp_va: 0x1001_6001_8000_0000,
                imp_va: 0xfff0_8000_0000_0000,
                exp_buf: Vec::new(),
                imp_hbm_buf: Vec::new(),
                imp_sram_buf: Vec::new(),
                events: Vec::new(),
                reads: Vec::new(),
                writes: Vec::new(),
                inject_err_on_op: None,
                inject_staging_err: None,
                stop_after_ops: None,
                retire_late_on_poll: None,
                poll_err_on_poll: None,
                max_hold_ticks: 4,
                sigterm_on_hold_tick: None,
                sigterm_pending: std::cell::Cell::new(false),
                in_hold: false,
                check_stopped_called_in_hold: std::cell::Cell::new(false),
                hold_polls: 0,
                hold_ticks: 0,
                last_hold_poll: None,
                fail_unmap_imp: false,
                op_count: 0,
            }
        }
    }

    impl P2pBackend for MockP2p {
        type DmabufToken = u32;

        fn meta(&self) -> &P2pSessionMeta {
            &self.meta
        }

        fn check_stopped(&self) -> Result<()> {
            if self.in_hold {
                self.check_stopped_called_in_hold.set(true);
            }
            if self.sigterm_pending.get() {
                return Err("stopped by SIGTERM/SIGINT; closing cards cleanly".into());
            }
            if let Some(limit) = self.stop_after_ops
                && self.op_count >= limit
            {
                return Err("stopped by SIGTERM/SIGINT; closing cards cleanly".into());
            }
            Ok(())
        }

        fn alloc_and_map_exp(&mut self, _bytes: u64) -> Result<(u64, u64)> {
            self.events.push("alloc_exp".into());
            Ok((77, self.exp_va))
        }

        fn export_dmabuf(&mut self, _exp_va: u64, _bytes: u64) -> Result<u32> {
            self.events.push("export_dmabuf".into());
            Ok(99)
        }

        fn import_dmabuf(&mut self, _token: &u32, _bytes: u64) -> Result<u64> {
            self.events.push("import_dmabuf".into());
            Ok(self.imp_va)
        }

        fn upload_exp_raw(
            &mut self,
            _exp_va: u64,
            data: &[u8],
        ) -> std::result::Result<(), PdmaP2pError> {
            if let Some((StagingOp::UploadExpRaw, kind)) = &self.inject_staging_err {
                return Err(match kind {
                    InjectedPdmaErr::PreSubmit(msg) => PdmaP2pError::PreSubmit((*msg).into()),
                    InjectedPdmaErr::PostSubmit(msg) => PdmaP2pError::PostSubmit {
                        stream: P2pStreamKind::ReadTx,
                        target: 101,
                        reason: (*msg).into(),
                    },
                });
            }
            self.exp_buf = data.to_vec();
            Ok(())
        }

        fn download_exp_raw(
            &mut self,
            _exp_va: u64,
            bytes: usize,
        ) -> std::result::Result<Vec<u8>, PdmaP2pError> {
            if let Some((StagingOp::DownloadExpRaw, kind)) = &self.inject_staging_err {
                return Err(match kind {
                    InjectedPdmaErr::PreSubmit(msg) => PdmaP2pError::PreSubmit((*msg).into()),
                    InjectedPdmaErr::PostSubmit(msg) => PdmaP2pError::PostSubmit {
                        stream: P2pStreamKind::WriteRx,
                        target: 102,
                        reason: (*msg).into(),
                    },
                });
            }
            Ok(self.exp_buf[..bytes].to_vec())
        }

        fn upload_imp(
            &mut self,
            dst_va: u64,
            data: &[u8],
        ) -> std::result::Result<(), PdmaP2pError> {
            if let Some((StagingOp::UploadImp, kind)) = &self.inject_staging_err {
                return Err(match kind {
                    InjectedPdmaErr::PreSubmit(msg) => PdmaP2pError::PreSubmit((*msg).into()),
                    InjectedPdmaErr::PostSubmit(msg) => PdmaP2pError::PostSubmit {
                        stream: P2pStreamKind::ReadTx,
                        target: 103,
                        reason: (*msg).into(),
                    },
                });
            }
            if dst_va == self.meta.local_sram_va {
                self.imp_sram_buf = data.to_vec();
            } else {
                self.imp_hbm_buf = data.to_vec();
            }
            Ok(())
        }

        fn download_imp(
            &mut self,
            src_va: u64,
            bytes: usize,
        ) -> std::result::Result<Vec<u8>, PdmaP2pError> {
            if let Some((StagingOp::DownloadImp, kind)) = &self.inject_staging_err {
                return Err(match kind {
                    InjectedPdmaErr::PreSubmit(msg) => PdmaP2pError::PreSubmit((*msg).into()),
                    InjectedPdmaErr::PostSubmit(msg) => PdmaP2pError::PostSubmit {
                        stream: P2pStreamKind::WriteRx,
                        target: 104,
                        reason: (*msg).into(),
                    },
                });
            }
            if src_va == self.meta.local_sram_va {
                Ok(self.imp_sram_buf[..bytes].to_vec())
            } else {
                Ok(self.imp_hbm_buf[..bytes].to_vec())
            }
        }

        fn pdma_read(
            &mut self,
            peer_va: u64,
            local_dst: u64,
            bytes: u32,
        ) -> std::result::Result<Duration, PdmaP2pError> {
            self.op_count += 1;
            self.reads.push((peer_va, local_dst, bytes));
            self.events.push(format!("pdma_read:{bytes}"));
            if let Some((at, kind)) = &self.inject_err_on_op
                && *at == self.op_count
            {
                return Err(match kind {
                    InjectedPdmaErr::PreSubmit(msg) => PdmaP2pError::PreSubmit((*msg).into()),
                    InjectedPdmaErr::PostSubmit(msg) => PdmaP2pError::PostSubmit {
                        stream: P2pStreamKind::ReadTx,
                        target: self.op_count as u64,
                        reason: (*msg).into(),
                    },
                });
            }
            let data = self.exp_buf[..bytes as usize].to_vec();
            if local_dst == self.meta.local_sram_va {
                self.imp_sram_buf = data;
            } else {
                self.imp_hbm_buf = data;
            }
            Ok(Duration::from_micros(5))
        }

        fn pdma_write(
            &mut self,
            local_src: u64,
            peer_va: u64,
            bytes: u32,
        ) -> std::result::Result<Duration, PdmaP2pError> {
            self.op_count += 1;
            self.writes.push((local_src, peer_va, bytes));
            self.events.push(format!("pdma_write:{bytes}"));
            if let Some((at, kind)) = &self.inject_err_on_op
                && *at == self.op_count
            {
                return Err(match kind {
                    InjectedPdmaErr::PreSubmit(msg) => PdmaP2pError::PreSubmit((*msg).into()),
                    InjectedPdmaErr::PostSubmit(msg) => PdmaP2pError::PostSubmit {
                        stream: P2pStreamKind::WriteRx,
                        target: self.op_count as u64,
                        reason: (*msg).into(),
                    },
                });
            }
            self.exp_buf = self.imp_hbm_buf[..bytes as usize].to_vec();
            Ok(Duration::from_micros(5))
        }

        fn poll_p2p_completion(
            &mut self,
            card: P2pCardRole,
            stream: P2pStreamKind,
            target: u64,
        ) -> std::result::Result<bool, String> {
            self.in_hold = true;
            self.hold_polls += 1;
            self.last_hold_poll = Some((card, stream, target));
            self.events.push(format!(
                "hold_poll:{}:{}:{target}",
                card.name(),
                stream.name()
            ));
            if self.poll_err_on_poll == Some(self.hold_polls) {
                return Err("injected cg_get_info error during hold".into());
            }
            Ok(self.retire_late_on_poll == Some(self.hold_polls))
        }

        fn hold_sleep_1s(&mut self, elapsed_secs: u64) -> bool {
            self.hold_ticks = elapsed_secs;
            self.events.push(format!("hold_sleep:{elapsed_secs}s"));
            if self.sigterm_on_hold_tick == Some(elapsed_secs) {
                self.sigterm_pending.set(true);
                self.events.push("sigterm_received_during_hold".into());
            }
            elapsed_secs < self.max_hold_ticks
        }

        fn unmap_imp(&mut self, _imp_va: u64) -> Result<()> {
            self.events.push("unmap_imp".into());
            if self.fail_unmap_imp {
                return Err("injected unmap_imp failure".into());
            }
            Ok(())
        }

        fn close_dmabuf(&mut self, _token: u32) {
            self.events.push("close_dmabuf".into());
        }

        fn unmap_and_free_exp(&mut self, _exp_handle: u64, _exp_va: u64) -> Result<()> {
            self.events.push("free_exp".into());
            Ok(())
        }

        fn close_clean(&mut self) -> Result<()> {
            self.events.push("close_clean".into());
            Ok(())
        }

        fn close_after_imp_unmap_error(&mut self, _token: u32) {
            self.events.push("close_after_imp_unmap_error".into());
        }
    }

    #[test]
    fn pcie_p2p_bounds_validator_checks_import_and_local_spans_before_copy() {
        let imp = 0xfff0_8000_0000_0000u64;
        let db_len = 32u64 << 20;
        let loc_span = (0x1001_6001_6000_0000u64, 32u32 << 20);
        let loc = loc_span.0 + (1 << 20);

        assert!(validate_p2p_copy_span(imp, db_len, imp, loc_span, loc, 4096).is_ok());
        assert!(validate_p2p_copy_span(imp, db_len, imp, loc_span, loc, 16 << 20).is_ok());
        // Zero length
        assert!(validate_p2p_copy_span(imp, db_len, imp, loc_span, loc, 0).is_err());
        // Bad import VA (0, HBM VA, MSI-X hole)
        assert!(validate_p2p_copy_span(0, db_len, 0, loc_span, loc, 4096).is_err());
        assert!(
            validate_p2p_copy_span(0x1001_6001_6000_0000, db_len, 0x1001_6001_6000_0000, loc_span, loc, 4096).is_err()
        );
        assert!(
            validate_p2p_copy_span(0xfff0_77ff_ffff_0000, db_len, 0xfff0_77ff_ffff_0000, loc_span, loc, 4096).is_err()
        );
        // Peer span exceeds dmabuf or overflows
        assert!(validate_p2p_copy_span(imp, 4096, imp, loc_span, loc, 8192).is_err());
        assert!(validate_p2p_copy_span(imp, db_len, imp - 4096, loc_span, loc, 4096).is_err());
        assert!(validate_p2p_copy_span(imp, db_len, u64::MAX - 16, loc_span, loc, 4096).is_err());
        // Local span out of bounds
        assert!(validate_p2p_copy_span(imp, db_len, imp, loc_span, loc_span.0 - 4096, 4096).is_err());
        assert!(
            validate_p2p_copy_span(imp, db_len, imp, (loc_span.0, 4096), loc_span.0, 8192).is_err()
        );
    }

    #[test]
    fn pcie_p2p_one_issues_strictly_one_4kib_read_and_lifo_teardown() {
        let mut m = MockP2p::new();
        execute_p2p_session(P2pMode::OneRead4K, &mut m).unwrap();
        assert_eq!(m.reads.len(), 1);
        assert_eq!(m.reads[0].2, 4096);
        assert!(m.writes.is_empty());
        assert_eq!(
            m.events,
            vec![
                "alloc_exp",
                "export_dmabuf",
                "import_dmabuf",
                "pdma_read:4096",
                "unmap_imp",
                "close_dmabuf",
                "free_exp",
                "close_clean",
            ]
        );
    }

    #[test]
    fn pcie_p2p_read_only_and_write_only_strictly_separate_directions() {
        let mut mr = MockP2p::new();
        execute_p2p_session(P2pMode::ReadOnly, &mut mr).unwrap();
        // 5 HBM + 4 SRAM sizes, each 1 verified + 8 timed = 81 reads, 0 writes.
        assert_eq!(mr.reads.len(), (5 + 4) * (1 + BENCH_ITERS));
        assert!(mr.writes.is_empty());

        let mut mw = MockP2p::new();
        execute_p2p_session(P2pMode::WriteOnly, &mut mw).unwrap();
        // 5 HBM sizes, each 1 verified + 8 timed = 45 writes, 0 reads.
        assert_eq!(mw.writes.len(), 5 * (1 + BENCH_ITERS));
        assert!(mw.reads.is_empty());
    }

    #[test]
    fn pcie_p2p_post_submit_errors_hold_with_zero_unmap_or_free() {
        // Every post-submit error (timeout, scal_stream_submit failure, non-timeout
        // wait failure, cg_get_info failure) MUST enter HOLDING with 0 further copies
        // and 0 unmap/close/free calls.
        let cases = [
            (P2pMode::OneRead4K, 1usize, "timeout after 2s"),
            (P2pMode::ReadOnly, 3usize, "scal_stream_submit returned -1"),
            (P2pMode::WriteOnly, 2usize, "post-submit wait error: scal_completion_group_wait returned -5"),
            (P2pMode::ReadOnly, 1usize, "post-submit wait error: scal_completion_group_get_infoV3 returned -2"),
        ];
        for (mode, fail_at, msg) in cases {
            let mut m = MockP2p::new();
            m.inject_err_on_op = Some((fail_at, InjectedPdmaErr::PostSubmit(msg)));
            m.max_hold_ticks = 3;
            let err = execute_p2p_session(mode, &mut m).unwrap_err();
            assert!(err.to_string().contains("HOLDING"), "unexpected err: {err}");
            assert_eq!(m.op_count, fail_at, "must issue ZERO further copies after post-submit error");
            assert_eq!(m.hold_polls, 3, "must poll completion counter once per tick while holding");
            assert!(
                !m.events.iter().any(|e| e == "unmap_imp" || e == "close_dmabuf" || e == "free_exp" || e == "close_clean"),
                "post-submit error path must NEVER unmap/free/close while unretired: {:?}",
                m.events
            );
        }

        // Contrast: PreSubmit error strictly BEFORE scal_stream_submit DOES clean LIFO teardown.
        let mut pre = MockP2p::new();
        pre.inject_err_on_op = Some((1, InjectedPdmaErr::PreSubmit("pre-submit span check failed")));
        let err = execute_p2p_session(P2pMode::OneRead4K, &mut pre).unwrap_err();
        assert!(err.to_string().contains("pre-submit"));
        assert_eq!(pre.hold_polls, 0);
        assert!(pre.events.contains(&"unmap_imp".to_owned()));
        assert!(pre.events.contains(&"free_exp".to_owned()));
    }

    #[test]
    fn pcie_p2p_late_retirement_during_hold_runs_lifo_teardown_and_exits_nonzero() {
        let mut m = MockP2p::new();
        m.inject_err_on_op = Some((
            1,
            InjectedPdmaErr::PostSubmit("mod 4 pdma_tx0 P2P READ timeout after 2s"),
        ));
        // Poll 1: not yet retired; Poll 2: transient poll error (must keep holding!);
        // Poll 3 (after 2s hold): retires late -> normal LIFO teardown + non-zero Err!
        m.poll_err_on_poll = Some(2);
        m.retire_late_on_poll = Some(3);
        m.max_hold_ticks = 10;

        let err = execute_p2p_session(P2pMode::OneRead4K, &mut m).unwrap_err();
        assert!(
            err.to_string().contains("retired late after 2s"),
            "late retirement must still exit non-zero with elapsed time: {err}"
        );
        assert_eq!(m.op_count, 1, "must issue ZERO further copies");
        assert_eq!(m.hold_polls, 3);
        let pos_poll3 = m
            .events
            .iter()
            .rposition(|e| e.starts_with("hold_poll:"))
            .unwrap();
        let pos_unmap = m.events.iter().position(|e| e == "unmap_imp").unwrap();
        let pos_close = m.events.iter().position(|e| e == "close_dmabuf").unwrap();
        let pos_free = m.events.iter().position(|e| e == "free_exp").unwrap();
        let pos_clean = m.events.iter().position(|e| e == "close_clean").unwrap();
        assert!(
            pos_poll3 < pos_unmap
                && pos_unmap < pos_close
                && pos_close < pos_free
                && pos_free < pos_clean,
            "LIFO teardown must occur strictly AFTER late retirement: {:?}",
            m.events
        );
    }

    #[test]
    fn pcie_p2p_sigterm_during_hold_does_not_end_hold_or_unmap() {
        // Case 1: SIGTERM arrives on hold tick 1 while copy NEVER retires -> hold continues
        // for all remaining ticks, check_stopped() is NEVER called, 0 unmap/free/close.
        let mut m = MockP2p::new();
        m.inject_err_on_op = Some((1, InjectedPdmaErr::PostSubmit("timeout after 2s")));
        m.sigterm_on_hold_tick = Some(1);
        m.max_hold_ticks = 5;

        let err = execute_p2p_session(P2pMode::OneRead4K, &mut m).unwrap_err();
        assert!(err.to_string().contains("HOLDING"));
        assert!(m.sigterm_pending.get(), "SIGTERM must have been delivered");
        assert!(
            !m.check_stopped_called_in_hold.get(),
            "hold loop must NEVER check STOP_REQUESTED/SIGTERM"
        );
        assert_eq!(
            m.hold_ticks, 5,
            "SIGTERM on tick 1 must NOT prematurely terminate the hold"
        );
        assert_eq!(m.hold_polls, 5);
        assert!(
            !m.events.iter().any(|e| e == "unmap_imp" || e == "close_dmabuf" || e == "free_exp" || e == "close_clean"),
            "SIGTERM during unretired hold must NEVER unmap/free/close: {:?}",
            m.events
        );

        // Case 2: SIGTERM arrives on tick 1, then copy retires late on poll 4 ->
        // ignores SIGTERM until retired, THEN runs strict LIFO teardown and exits non-zero.
        let mut m2 = MockP2p::new();
        m2.inject_err_on_op = Some((1, InjectedPdmaErr::PostSubmit("timeout after 2s")));
        m2.sigterm_on_hold_tick = Some(1);
        m2.retire_late_on_poll = Some(4);
        m2.max_hold_ticks = 10;

        let err2 = execute_p2p_session(P2pMode::OneRead4K, &mut m2).unwrap_err();
        assert!(err2.to_string().contains("retired late after 3s"));
        assert!(m2.sigterm_pending.get());
        assert!(!m2.check_stopped_called_in_hold.get());
        assert_eq!(m2.hold_polls, 4);
        let pos_sig = m2
            .events
            .iter()
            .position(|e| e == "sigterm_received_during_hold")
            .unwrap();
        let pos_unmap = m2.events.iter().position(|e| e == "unmap_imp").unwrap();
        let pos_close = m2.events.iter().position(|e| e == "close_dmabuf").unwrap();
        let pos_free = m2.events.iter().position(|e| e == "free_exp").unwrap();
        assert!(pos_sig < pos_unmap && pos_unmap < pos_close && pos_close < pos_free);
    }

    #[test]
    fn pcie_p2p_sigterm_stops_between_copies_and_unmaps_importer_before_freeing_exporter() {
        let mut m = MockP2p::new();
        m.stop_after_ops = Some(2);
        let err = execute_p2p_session(P2pMode::ReadOnly, &mut m).unwrap_err();
        assert!(err.to_string().contains("SIGTERM"));
        assert_eq!(m.op_count, 2);
        let pos_unmap = m.events.iter().position(|e| e == "unmap_imp").unwrap();
        let pos_close = m.events.iter().position(|e| e == "close_dmabuf").unwrap();
        let pos_free = m.events.iter().position(|e| e == "free_exp").unwrap();
        assert!(pos_unmap < pos_close && pos_close < pos_free);
    }

    #[test]
    fn pcie_p2p_bad_import_va_aborts_before_first_copy_with_lifo_teardown() {
        let mut m = MockP2p::new();
        m.imp_va = 0xfff0_77ff_ffff_0000; // MSI-X hole!
        assert!(execute_p2p_session(P2pMode::OneRead4K, &mut m).is_err());
        assert!(m.reads.is_empty() && m.writes.is_empty());
        assert_eq!(
            m.events,
            vec![
                "alloc_exp",
                "export_dmabuf",
                "import_dmabuf",
                "unmap_imp",
                "close_dmabuf",
                "free_exp",
                "close_clean",
            ]
        );
    }

    #[test]
    fn pcie_p2p_refuses_exporter_free_if_importer_unmap_fails() {
        let mut m = MockP2p::new();
        m.fail_unmap_imp = true;
        assert!(execute_p2p_session(P2pMode::OneRead4K, &mut m).is_err());
        assert!(!m.events.iter().any(|e| e == "free_exp"));
        assert_eq!(
            m.events.last().map(String::as_str),
            Some("close_after_imp_unmap_error")
        );
    }

    #[test]
    fn pcie_p2p_first_upload_exp_raw_post_submit_holds_exporter_before_any_p2p_copy() {
        // Very first upload (upload_exp_raw on exporter mod 5 / accel1 / pdma_tx0)
        // fails after submit BEFORE any P2P copy is issued -> MUST hold exporter
        // pinned with 0 P2P copies and 0 unmap/free/close!
        let mut m = MockP2p::new();
        m.inject_staging_err = Some((
            StagingOp::UploadExpRaw,
            InjectedPdmaErr::PostSubmit("mod 5 pdma_tx0 upload_exp_raw chunk 1/1 timeout"),
        ));
        m.max_hold_ticks = 3;
        let err = execute_p2p_session(P2pMode::OneRead4K, &mut m).unwrap_err();
        let s = err.to_string();
        assert!(
            s.contains("HOLDING")
                && s.contains("card=mod5(0000:01:00.0)")
                && s.contains("accel=accel1")
                && s.contains("role=exporter")
                && s.contains("stream=pdma_tx0"),
            "unexpected HOLDING message: {s}"
        );
        assert!(m.reads.is_empty() && m.writes.is_empty(), "0 P2P copies may run");
        assert_eq!(
            m.last_hold_poll,
            Some((P2pCardRole::Exporter, P2pStreamKind::ReadTx, 101))
        );
        assert!(
            !m.events.iter().any(|e| e == "unmap_imp" || e == "close_dmabuf" || e == "free_exp" || e == "close_clean"),
            "must NEVER unmap/free exporter HBM while upload_exp_raw may still run: {:?}",
            m.events
        );

        // Late retirement on exporter runs normal LIFO teardown and exits non-zero.
        let mut m_late = MockP2p::new();
        m_late.inject_staging_err = Some((
            StagingOp::UploadExpRaw,
            InjectedPdmaErr::PostSubmit("mod 5 pdma_tx0 upload_exp_raw timeout"),
        ));
        m_late.retire_late_on_poll = Some(2);
        let err_late = execute_p2p_session(P2pMode::OneRead4K, &mut m_late).unwrap_err();
        assert!(err_late.to_string().contains("retired late after 1s on mod5(accel1, pdma_tx0)"));
        assert!(m_late.events.contains(&"unmap_imp".to_owned()));
        assert!(m_late.events.contains(&"free_exp".to_owned()));
    }

    #[test]
    fn pcie_p2p_all_four_staging_copies_hold_on_post_submit_and_lifo_on_pre_submit() {
        let cases = [
            (
                P2pMode::OneRead4K,
                StagingOp::UploadExpRaw,
                P2pCardRole::Exporter,
                P2pStreamKind::ReadTx,
                101u64,
                "card=mod5(0000:01:00.0)",
                "accel=accel1",
                0usize,
            ),
            (
                P2pMode::OneRead4K,
                StagingOp::UploadImp,
                P2pCardRole::Importer,
                P2pStreamKind::ReadTx,
                103u64,
                "card=mod4(0000:02:00.0)",
                "accel=accel7",
                0usize,
            ),
            (
                P2pMode::OneRead4K,
                StagingOp::DownloadImp,
                P2pCardRole::Importer,
                P2pStreamKind::WriteRx,
                104u64,
                "card=mod4(0000:02:00.0)",
                "accel=accel7",
                1usize,
            ),
            (
                P2pMode::WriteOnly,
                StagingOp::DownloadExpRaw,
                P2pCardRole::Exporter,
                P2pStreamKind::WriteRx,
                102u64,
                "card=mod5(0000:01:00.0)",
                "accel=accel1",
                1usize,
            ),
        ];

        for (mode, op, want_card, want_stream, want_target, want_card_str, want_accel_str, want_p2p_ops) in cases {
            // PostSubmit -> HOLDING on the exact stuck card + stream, 0 unmap/free/close.
            let mut m = MockP2p::new();
            m.inject_staging_err = Some((op, InjectedPdmaErr::PostSubmit("injected staging post-submit error")));
            m.max_hold_ticks = 2;
            let err = execute_p2p_session(mode, &mut m).unwrap_err();
            let s = err.to_string();
            assert!(
                s.contains("HOLDING")
                    && s.contains(want_card_str)
                    && s.contains(want_accel_str)
                    && s.contains(want_stream.name()),
                "bad HOLDING message: {s}"
            );
            assert_eq!(m.op_count, want_p2p_ops);
            assert_eq!(m.last_hold_poll, Some((want_card, want_stream, want_target)));
            assert!(
                !m.events.iter().any(|e| e == "unmap_imp" || e == "close_dmabuf" || e == "free_exp" || e == "close_clean"),
                "staging PostSubmit must NEVER unmap/free/close: {:?}",
                m.events
            );

            // PreSubmit -> normal LIFO teardown, 0 hold polls.
            let mut pre = MockP2p::new();
            pre.inject_staging_err = Some((op, InjectedPdmaErr::PreSubmit("injected staging pre-submit error")));
            let err_pre = execute_p2p_session(mode, &mut pre).unwrap_err();
            assert!(err_pre.to_string().contains("pre-submit"));
            assert_eq!(pre.hold_polls, 0);
            let p_unmap = pre.events.iter().position(|e| e == "unmap_imp").unwrap();
            let p_close = pre.events.iter().position(|e| e == "close_dmabuf").unwrap();
            let p_free = pre.events.iter().position(|e| e == "free_exp").unwrap();
            assert!(p_unmap < p_close && p_close < p_free);
        }
    }
}
