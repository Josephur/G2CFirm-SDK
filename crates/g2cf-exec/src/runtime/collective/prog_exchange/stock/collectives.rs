// SPDX-License-Identifier: MIT OR Apache-2.0
//! Ready-to-run multi-card collective qualification mode (`g2cf-net prog-exchange --collectives`)
//! exercising `broadcast`, `send_recv`, `reduce_scatter`, and bit-exact fixed-order FP32/BF16
//! `all_reduce` (both gather-then-sum and reduce-scatter-then-all-gather) across the #175 size
//! sweep (`2 KiB..=9 MiB` per peer) on pinned `nic-up-prog` (`03bfe56d`) with zero firmware changes.

mod hw_reduce;

use super::*;
use crate::{
    packets::dag::{
        DEFAULT_STRIPE_CUTOFF_BYTES, DirectedTransfer, EdmaTransfer, ExchangePlan,
        ExchangeStepSpec, MAX_EXCHANGE_BYTES, Node, Operation,
    },
    tpc::{
        Authenticated, Cache, Element, IndexSpace, KERNEL_BYTES, Tensor,
        native::reduce::{FixedOrderReduce, ReduceDtype, f32_to_bf16_tpc},
    },
};

/// Default #175 per-peer byte size sweep (2 KiB, 8 KiB, 35 KiB, 135 KiB, 1 MiB, 9 MiB),
/// every entry 128-byte and 256-byte aligned (covering 1-port `<= 8 KiB` and 3-port `> 8 KiB`).
pub const COLLECTIVES_DEFAULT_SIZES: [u32; 6] = [
    2_048,
    8_192,
    35_840,
    138_240,
    1_048_576,
    9_437_184,
];

/// Default number of chained steps per collective case (keeps 9 MiB sweeps well inside HBM
/// and lease budgets across 2, 4, and 8 cards).
pub const COLLECTIVES_DEFAULT_STEPS: u32 = 4;

/// User-selectable collective pattern filter for `g2cf-net prog-exchange --collectives`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollectivePattern {
    All,
    Broadcast,
    SendRecv,
    ReduceScatterFp32,
    ReduceScatterBf16,
    AllReduceFp32,
    AllReduceBf16,
    HwReduceFp32,
    HwReduceBf16,
}

impl CollectivePattern {
    /// NIC ADD is deliberately excluded from the default suite.
    pub const fn hardware_add(self) -> bool {
        matches!(self, Self::HwReduceFp32 | Self::HwReduceBf16)
    }

    /// Keep all three byte stripes element aligned, including the last.
    pub fn default_sizes(self) -> Vec<u32> {
        if self.hardware_add() {
            vec![2048, 8192, 36_864, 138_240, 1_047_552, 9_437_184]
        } else {
            COLLECTIVES_DEFAULT_SIZES.to_vec()
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "all" => Ok(Self::All),
            "hw-reduce-fp32" => Ok(Self::HwReduceFp32),
            "hw-reduce-bf16" => Ok(Self::HwReduceBf16),
            "broadcast" | "bcast" => Ok(Self::Broadcast),
            "send-recv" | "send_recv" | "sendrecv" => Ok(Self::SendRecv),
            "reduce-scatter-fp32" | "reduce_scatter_fp32" | "rs-fp32" => {
                Ok(Self::ReduceScatterFp32)
            }
            "reduce-scatter-bf16" | "reduce_scatter_bf16" | "rs-bf16" => {
                Ok(Self::ReduceScatterBf16)
            }
            "all-reduce-fp32" | "all_reduce_fp32" | "ar-fp32" => Ok(Self::AllReduceFp32),
            "all-reduce-bf16" | "all_reduce_bf16" | "ar-bf16" => Ok(Self::AllReduceBf16),
            other => Err(format!(
                "invalid --pattern '{other}' (expected all, broadcast, send-recv, reduce-scatter-fp32, reduce-scatter-bf16, all-reduce-fp32, all-reduce-bf16, hw-reduce-fp32, or hw-reduce-bf16)"
            )
            .into()),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::HwReduceFp32 => "hw-reduce-fp32",
            Self::HwReduceBf16 => "hw-reduce-bf16",
            Self::Broadcast => "broadcast",
            Self::SendRecv => "send-recv",
            Self::ReduceScatterFp32 => "reduce-scatter-fp32",
            Self::ReduceScatterBf16 => "reduce-scatter-bf16",
            Self::AllReduceFp32 => "all-reduce-fp32",
            Self::AllReduceBf16 => "all-reduce-bf16",
        }
    }

    fn cases(self) -> &'static [CollectiveCase] {
        use CollectiveCase::*;
        use ReduceDtype::{Bf16, Fp32};
        match self {
            Self::All => &[
                Broadcast,
                SendRecv,
                ReduceScatter(Fp32),
                ReduceScatter(Bf16),
                AllReduceGather(Fp32),
                AllReduceRsAg(Fp32),
                AllReduceGather(Bf16),
                AllReduceRsAg(Bf16),
            ],
            Self::HwReduceFp32 => &[HwAdd(Fp32)],
            Self::HwReduceBf16 => &[HwAdd(Bf16)],
            Self::Broadcast => &[Broadcast],
            Self::SendRecv => &[SendRecv],
            Self::ReduceScatterFp32 => &[ReduceScatter(Fp32)],
            Self::ReduceScatterBf16 => &[ReduceScatter(Bf16)],
            Self::AllReduceFp32 => &[AllReduceGather(Fp32), AllReduceRsAg(Fp32)],
            Self::AllReduceBf16 => &[AllReduceGather(Bf16), AllReduceRsAg(Bf16)],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CollectiveCase {
    Broadcast,
    SendRecv,
    ReduceScatter(ReduceDtype),
    AllReduceGather(ReduceDtype),
    HwAdd(ReduceDtype),
    AllReduceRsAg(ReduceDtype),
}

impl CollectiveCase {
    const fn name(self) -> &'static str {
        match self {
            Self::Broadcast => "broadcast",
            Self::SendRecv => "send-recv",
            Self::HwAdd(ReduceDtype::Fp32) => "hw-reduce-fp32",
            Self::HwAdd(ReduceDtype::Bf16) => "hw-reduce-bf16",
            Self::ReduceScatter(ReduceDtype::Fp32) => "reduce-scatter-fp32",
            Self::ReduceScatter(ReduceDtype::Bf16) => "reduce-scatter-bf16",
            Self::AllReduceGather(ReduceDtype::Fp32) => "all-reduce-gather-fp32",
            Self::AllReduceGather(ReduceDtype::Bf16) => "all-reduce-gather-bf16",
            Self::AllReduceRsAg(ReduceDtype::Fp32) => "all-reduce-rsag-fp32",
            Self::AllReduceRsAg(ReduceDtype::Bf16) => "all-reduce-rsag-bf16",
        }
    }

    const fn wire_bytes(self, n: usize, steps: u32, max_bytes: u64) -> u64 {
        let s = steps as u64;
        let peers = (n - 1) as u64;
        match self {
            Self::Broadcast | Self::SendRecv | Self::HwAdd(_) => 2 * s * max_bytes,
            Self::ReduceScatter(_) => 2 * peers * s * max_bytes,
            Self::AllReduceGather(_) => (n as u64) * s * max_bytes,
            Self::AllReduceRsAg(_) => (3 * n as u64 - 2) * s * max_bytes,
        }
    }

    const fn data_bytes(self, n: usize, steps: u32, max_bytes: u64) -> u64 {
        let s = steps as u64;
        match self {
            Self::HwAdd(_) => 512 * s,
            Self::Broadcast | Self::SendRecv | Self::AllReduceGather(_) => {
                2 * s * max_bytes + 256 * s
            }
            Self::ReduceScatter(_) => (n as u64 + 1) * s * max_bytes + 256 * s,
            Self::AllReduceRsAg(_) => 2 * (n as u64) * s * max_bytes + 512 * s,
        }
    }
}

#[derive(Clone, Copy)]
struct CardPlacement {
    wire: ExchangeMemory,
    data: Span,
    code_copy: Span,
    code_fp32: Span,
    code_bf16: Span,
}

impl CardPlacement {
    fn code_envelope(self) -> Span {
        // Offline dry-run allocates all 3 kernel windows contiguously.
        self.code_copy
    }
}

struct Kernels<'a> {
    copy: &'a Authenticated<'a>,
    fp32: &'a Authenticated<'a>,
    bf16: &'a Authenticated<'a>,
    fp32_plan: FixedOrderReduce,
    bf16_plan: FixedOrderReduce,
}

impl<'a> Kernels<'a> {
    fn reduce(&self, dtype: ReduceDtype) -> (FixedOrderReduce, &'a Authenticated<'a>) {
        match dtype {
            ReduceDtype::Fp32 => (self.fp32_plan, self.fp32),
            ReduceDtype::Bf16 => (self.bf16_plan, self.bf16),
        }
    }
}

/// Per-card buffer slices allocated from the card's wire lease and data arena for one case.
struct CaseBuffers {
    input: Span,
    tx: Span,
    rx: Span,
    ag_tx: Option<Span>,
    ag_rx: Option<Span>,
    output: Span,
    ticks: Span,
}

impl CaseBuffers {
    fn new(p: CardPlacement, case: CollectiveCase, n: usize, steps: u32, bytes: u32) -> Result<Self> {
        let mut h = Arena::hbm(p.data.address(), p.data.bytes())?;
        let mut w = Arena::hbm(p.wire.hbm.address(), p.wire.hbm.bytes())?;
        let b = u64::from(bytes);
        let s = u64::from(steps);
        let peers = (n - 1) as u64;
        let (in_b, tx_b, rx_b, ag_tx_b, ag_rx_b, out_b, tick_b) = match case {
            CollectiveCase::Broadcast | CollectiveCase::SendRecv => {
                (s * b, s * b, s * b, 0, 0, s * b, s * 256)
            }
            CollectiveCase::HwAdd(_) => {
                let tx = w.persistent(s * b, 128)?;
                let rx = w.persistent(s * b, 128)?;
                return Ok(Self {
                    input: tx, tx, rx, output: rx, ag_tx: None, ag_rx: None,
                    ticks: h.persistent(s * 512, 128)?,
                });
            }
            CollectiveCase::ReduceScatter(_) => {
                (s * n as u64 * b, s * peers * b, s * peers * b, 0, 0, s * b, s * 256)
            }
            CollectiveCase::AllReduceGather(_) => {
                (s * b, s * b, s * peers * b, 0, 0, s * b, s * 256)
            }
            CollectiveCase::AllReduceRsAg(_) => (
                s * n as u64 * b,
                s * peers * b,
                s * peers * b,
                s * b,
                s * peers * b,
                s * n as u64 * b,
                s * 512,
            ),
        };
        Ok(Self {
            input: h.persistent(in_b, 128)?,
            tx: w.persistent(tx_b, 128)?,
            rx: w.persistent(rx_b, 128)?,
            ag_tx: if ag_tx_b > 0 { Some(w.persistent(ag_tx_b, 128)?) } else { None },
            ag_rx: if ag_rx_b > 0 { Some(w.persistent(ag_rx_b, 128)?) } else { None },
            output: h.persistent(out_b, 128)?,
            ticks: h.persistent(tick_b, 128)?,
        })
    }
}

fn send_recv_transfers_for_step(
    n: usize,
    k: usize,
    bufs: &[CaseBuffers],
    bytes: u64,
) -> Result<Vec<DirectedTransfer>> {
    let mut out = Vec::new();
    match k % 3 {
        0 => {
            // Ring shift: c -> (c + 1) % n
            for c in 0..n {
                let dst = (c + 1) % n;
                out.push(DirectedTransfer {
                    src_card: c,
                    dst_card: dst,
                    send_span: at(bufs[c].tx, k, bytes)?,
                    recv_span: at(bufs[dst].rx, k, bytes)?,
                });
            }
        }
        1 => {
            // Single point-to-point pair: 0 -> n - 1
            out.push(DirectedTransfer {
                src_card: 0,
                dst_card: n - 1,
                send_span: at(bufs[0].tx, k, bytes)?,
                recv_span: at(bufs[n - 1].rx, k, bytes)?,
            });
        }
        _ => {
            // Disjoint bidirectional pairs: (0 <-> 1), (2 <-> 3), ...
            for p in 0..(n / 2) {
                let a = 2 * p;
                let b = 2 * p + 1;
                out.push(DirectedTransfer {
                    src_card: a,
                    dst_card: b,
                    send_span: at(bufs[a].tx, k, bytes)?,
                    recv_span: at(bufs[b].rx, k, bytes)?,
                });
                out.push(DirectedTransfer {
                    src_card: b,
                    dst_card: a,
                    send_span: at(bufs[b].tx, k, bytes)?,
                    recv_span: at(bufs[a].rx, k, bytes)?,
                });
            }
        }
    }
    Ok(out)
}

fn build_plan(
    modules: &[u8],
    memory: &[ExchangeMemory],
    bufs: &[CaseBuffers],
    case: CollectiveCase,
    steps: u32,
    bytes: u32,
) -> Result<ExchangePlan> {
    let n = modules.len();
    let b = u64::from(bytes);
    let mut specs = Vec::new();
    for k in 0..steps as usize {
        match case {
            CollectiveCase::HwAdd(dtype) => specs.extend(hw_reduce::steps(bufs, k, b, dtype)?),
            CollectiveCase::Broadcast => {
                let root = k % n;
                let mut rx_row = vec![None; n];
                for (dst, slot) in rx_row.iter_mut().enumerate() {
                    if dst != root {
                        *slot = Some(at(bufs[dst].rx, k, b)?);
                    }
                }
                specs.push(ExchangeStepSpec::broadcast(
                    n,
                    root,
                    at(bufs[root].tx, k, b)?,
                    rx_row,
                )?);
            }
            CollectiveCase::SendRecv => {
                let transfers = send_recv_transfers_for_step(n, k, bufs, b)?;
                specs.push(ExchangeStepSpec::send_recv(n, &transfers)?);
            }
            CollectiveCase::ReduceScatter(_) => {
                let mut send_shards = vec![vec![None; n]; n];
                let mut recv_shards = vec![vec![None; n]; n];
                for src in 0..n {
                    for (i, dst) in (0..n).filter(|&d| d != src).enumerate() {
                        send_shards[src][dst] = Some(at(bufs[src].tx, k * (n - 1) + i, b)?);
                    }
                    for (i, peer) in (0..n).filter(|&p| p != src).enumerate() {
                        recv_shards[src][peer] = Some(at(bufs[src].rx, k * (n - 1) + i, b)?);
                    }
                }
                specs.push(ExchangeStepSpec::reduce_scatter(send_shards, recv_shards)?);
            }
            CollectiveCase::AllReduceGather(_) => {
                let mut tx = Vec::with_capacity(n);
                let mut rx = vec![vec![None; n]; n];
                for (c, buf) in bufs.iter().enumerate() {
                    tx.push(at(buf.tx, k, b)?);
                    for (i, src) in (0..n).filter(|&p| p != c).enumerate() {
                        rx[c][src] = Some(at(buf.rx, k * (n - 1) + i, b)?);
                    }
                }
                specs.push(ExchangeStepSpec::all_reduce_gather(tx, rx));
            }
            CollectiveCase::AllReduceRsAg(_) => {
                // Step 2*k: reduce_scatter
                let mut send_shards = vec![vec![None; n]; n];
                let mut recv_shards = vec![vec![None; n]; n];
                for src in 0..n {
                    for (i, dst) in (0..n).filter(|&d| d != src).enumerate() {
                        send_shards[src][dst] = Some(at(bufs[src].tx, k * (n - 1) + i, b)?);
                    }
                    for (i, peer) in (0..n).filter(|&p| p != src).enumerate() {
                        recv_shards[src][peer] = Some(at(bufs[src].rx, k * (n - 1) + i, b)?);
                    }
                }
                specs.push(ExchangeStepSpec::reduce_scatter(send_shards, recv_shards)?);
                // Step 2*k + 1: all_gather of the reduced shards
                let mut ag_tx = Vec::with_capacity(n);
                let mut ag_rx = vec![vec![None; n]; n];
                for (c, buf) in bufs.iter().enumerate() {
                    ag_tx.push(at(buf.ag_tx.ok_or("missing ag_tx")?, k, b)?);
                    let rx_span = buf.ag_rx.ok_or("missing ag_rx")?;
                    for (i, src) in (0..n).filter(|&p| p != c).enumerate() {
                        ag_rx[c][src] = Some(at(rx_span, k * (n - 1) + i, b)?);
                    }
                }
                specs.push(ExchangeStepSpec::all_gather(ag_tx, ag_rx));
            }
        }
    }
    let dtx: Vec<_> = memory.iter().map(|m| m.dummy_tx).collect();
    let drx: Vec<_> = memory.iter().map(|m| m.dummy_rx).collect();
    Ok(ExchangePlan::build(
        modules,
        &specs,
        &dtx,
        &drx,
        DEFAULT_STRIPE_CUTOFF_BYTES,
    )?
    .with_inter_step_barrier(true))
}

fn tpc_copy_op(
    kernel: &Authenticated<'_>,
    code: Span,
    src: Span,
    dst: Span,
) -> Result<Operation> {
    let rows = u32::try_from(src.bytes() / 256)?;
    Ok(Operation::Tpc(kernel.launch(
        &[src, dst, code],
        code,
        &[
            Tensor::dense(src, &[128, rows])?,
            Tensor::dense(dst, &[128, rows])?,
        ],
        &[],
        IndexSpace {
            base: [0; 5],
            grid: [1, rows, 1, 1, 1],
            box_size: [1, rows.div_ceil(24), 1, 1, 1],
            first_tpc: 0,
        },
        Cache::Prefetch,
    )?))
}

fn edma_copy_op(src: Span, dst: Span, elem: Element) -> Result<Operation> {
    Ok(Operation::Edma(EdmaTransfer::linear(
        src,
        dst,
        u32::try_from(src.bytes())?,
        elem,
    )?))
}

fn tpc_reduce_op(
    plan: FixedOrderReduce,
    kernel: &Authenticated<'_>,
    code: Span,
    inputs: &[Span],
    output: Span,
) -> Result<Operation> {
    let (views, space) = plan.launch_views(inputs, output)?;
    let mut owned = Vec::with_capacity(inputs.len() + 2);
    owned.extend_from_slice(inputs);
    owned.push(output);
    owned.push(code);
    Ok(Operation::Tpc(
        kernel.launch(&owned, code, &views, &[], space, Cache::Prefetch)?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn build_graph<'a>(
    plan: &'a ExchangePlan,
    card: usize,
    case: CollectiveCase,
    steps: usize,
    bytes: u64,
    p: CardPlacement,
    bufs: &[CaseBuffers],
    kernels: &Kernels<'a>,
) -> Result<ExchangeGraph<'a>> {
    let n = plan.card_count();
    let b = &bufs[card];
    let mut buffers = vec![b.input, b.tx, b.rx, b.output, b.ticks];
    buffers.extend(b.ag_tx);
    buffers.extend(b.ag_rx);

    let signal = |exch_id: usize| -> Result<Operation> {
        Ok(Operation::ExternalSignal(
            plan.signal_op(card, exch_id)?
                .with_timestamp(at(b.ticks, 2 * exch_id, 128)?),
        ))
    };
    let wait = |exch_id: usize| -> Result<Operation> {
        Ok(Operation::ExternalWait(
            plan.wait_op(card, exch_id)?
                .with_timestamp(at(b.ticks, 2 * exch_id + 1, 128)?),
        ))
    };

    let mut nodes = Vec::new();
    let mut prev: Vec<usize> = Vec::new();
    let mut used_kernels: Vec<(Span, &'a Authenticated<'a>)> = Vec::new();
    let mut add_kernel = |span: Span, k: &'a Authenticated<'a>| {
        if !used_kernels.iter().any(|(s, _)| *s == span) {
            used_kernels.push((span, k));
        }
    };

    match case {
        CollectiveCase::HwAdd(dtype) => return hw_reduce::graph(plan, card, b, dtype, bytes),
        CollectiveCase::Broadcast => {
            add_kernel(p.code_copy, kernels.copy);
            for k in 0..steps {
                let root = k % n;
                if card == root {
                    nodes.push(Node {
                        op: tpc_copy_op(kernels.copy, p.code_copy, at(b.input, k, bytes)?, at(b.tx, k, bytes)?)?,
                        after: prev,
                    });
                    prev = vec![nodes.len() - 1];
                }
                nodes.push(Node { op: signal(k)?, after: prev });
                let sig = nodes.len() - 1;
                nodes.push(Node { op: wait(k)?, after: vec![sig] });
                let w = nodes.len() - 1;
                if card != root {
                    nodes.push(Node {
                        op: tpc_copy_op(kernels.copy, p.code_copy, at(b.rx, k, bytes)?, at(b.output, k, bytes)?)?,
                        after: vec![w],
                    });
                    prev = vec![nodes.len() - 1];
                } else {
                    prev = vec![w];
                }
            }
        }
        CollectiveCase::SendRecv => {
            add_kernel(p.code_copy, kernels.copy);
            for k in 0..steps {
                let transfers = send_recv_transfers_for_step(n, k, bufs, bytes)?;
                let is_sender = transfers.iter().any(|t| t.src_card == card);
                let is_receiver = transfers.iter().any(|t| t.dst_card == card);
                if is_sender {
                    nodes.push(Node {
                        op: tpc_copy_op(kernels.copy, p.code_copy, at(b.input, k, bytes)?, at(b.tx, k, bytes)?)?,
                        after: prev,
                    });
                    prev = vec![nodes.len() - 1];
                }
                nodes.push(Node { op: signal(k)?, after: prev });
                let sig = nodes.len() - 1;
                nodes.push(Node { op: wait(k)?, after: vec![sig] });
                let w = nodes.len() - 1;
                if is_receiver {
                    nodes.push(Node {
                        op: tpc_copy_op(kernels.copy, p.code_copy, at(b.rx, k, bytes)?, at(b.output, k, bytes)?)?,
                        after: vec![w],
                    });
                    prev = vec![nodes.len() - 1];
                } else {
                    prev = vec![w];
                }
            }
        }
        CollectiveCase::ReduceScatter(dtype) => {
            let (rplan, rkern) = kernels.reduce(dtype);
            let rcode = match dtype {
                ReduceDtype::Fp32 => p.code_fp32,
                ReduceDtype::Bf16 => p.code_bf16,
            };
            add_kernel(rcode, rkern);
            for k in 0..steps {
                let mut prod = Vec::with_capacity(n - 1);
                for (i, dst) in (0..n).filter(|&d| d != card).enumerate() {
                    nodes.push(Node {
                        op: edma_copy_op(
                            at(b.input, k * n + dst, bytes)?,
                            at(b.tx, k * (n - 1) + i, bytes)?,
                            dtype.element(),
                        )?,
                        after: prev.clone(),
                    });
                    prod.push(nodes.len() - 1);
                }
                nodes.push(Node { op: signal(k)?, after: prod });
                let sig = nodes.len() - 1;
                nodes.push(Node { op: wait(k)?, after: vec![sig] });
                let w = nodes.len() - 1;

                // Fixed card order 0, 1, ..., n - 1.
                let mut r_inputs = Vec::with_capacity(n);
                for src in 0..n {
                    if src == card {
                        r_inputs.push(at(b.input, k * n + card, bytes)?);
                    } else {
                        let slot = src - usize::from(src > card);
                        r_inputs.push(at(b.rx, k * (n - 1) + slot, bytes)?);
                    }
                }
                nodes.push(Node {
                    op: tpc_reduce_op(rplan, rkern, rcode, &r_inputs, at(b.output, k, bytes)?)?,
                    after: vec![w],
                });
                prev = vec![nodes.len() - 1];
            }
        }
        CollectiveCase::AllReduceGather(dtype) => {
            let (rplan, rkern) = kernels.reduce(dtype);
            let rcode = match dtype {
                ReduceDtype::Fp32 => p.code_fp32,
                ReduceDtype::Bf16 => p.code_bf16,
            };
            add_kernel(rcode, rkern);
            for k in 0..steps {
                nodes.push(Node {
                    op: edma_copy_op(at(b.input, k, bytes)?, at(b.tx, k, bytes)?, dtype.element())?,
                    after: prev,
                });
                let prod = nodes.len() - 1;
                nodes.push(Node { op: signal(k)?, after: vec![prod] });
                let sig = nodes.len() - 1;
                nodes.push(Node { op: wait(k)?, after: vec![sig] });
                let w = nodes.len() - 1;

                let mut r_inputs = Vec::with_capacity(n);
                for src in 0..n {
                    if src == card {
                        r_inputs.push(at(b.input, k, bytes)?);
                    } else {
                        let slot = src - usize::from(src > card);
                        r_inputs.push(at(b.rx, k * (n - 1) + slot, bytes)?);
                    }
                }
                nodes.push(Node {
                    op: tpc_reduce_op(rplan, rkern, rcode, &r_inputs, at(b.output, k, bytes)?)?,
                    after: vec![w],
                });
                prev = vec![nodes.len() - 1];
            }
        }
        CollectiveCase::AllReduceRsAg(dtype) => {
            let (rplan, rkern) = kernels.reduce(dtype);
            let rcode = match dtype {
                ReduceDtype::Fp32 => p.code_fp32,
                ReduceDtype::Bf16 => p.code_bf16,
            };
            add_kernel(rcode, rkern);
            let ag_tx = b.ag_tx.ok_or("missing ag_tx")?;
            let ag_rx = b.ag_rx.ok_or("missing ag_rx")?;
            for k in 0..steps {
                let rs_id = 2 * k;
                let ag_id = 2 * k + 1;
                let mut prod = Vec::with_capacity(n - 1);
                for (i, dst) in (0..n).filter(|&d| d != card).enumerate() {
                    nodes.push(Node {
                        op: edma_copy_op(
                            at(b.input, k * n + dst, bytes)?,
                            at(b.tx, k * (n - 1) + i, bytes)?,
                            dtype.element(),
                        )?,
                        after: prev.clone(),
                    });
                    prod.push(nodes.len() - 1);
                }
                nodes.push(Node { op: signal(rs_id)?, after: prod });
                let sig0 = nodes.len() - 1;
                nodes.push(Node { op: wait(rs_id)?, after: vec![sig0] });
                let w0 = nodes.len() - 1;

                // Fixed card order 0, 1, ..., n - 1 -> write directly into ag_tx[k].
                let mut r_inputs = Vec::with_capacity(n);
                for src in 0..n {
                    if src == card {
                        r_inputs.push(at(b.input, k * n + card, bytes)?);
                    } else {
                        let slot = src - usize::from(src > card);
                        r_inputs.push(at(b.rx, k * (n - 1) + slot, bytes)?);
                    }
                }
                let reduced = at(ag_tx, k, bytes)?;
                nodes.push(Node {
                    op: tpc_reduce_op(rplan, rkern, rcode, &r_inputs, reduced)?,
                    after: vec![w0],
                });
                let red_idx = nodes.len() - 1;

                nodes.push(Node { op: signal(ag_id)?, after: vec![red_idx] });
                let sig1 = nodes.len() - 1;
                nodes.push(Node { op: wait(ag_id)?, after: vec![sig1] });
                let w1 = nodes.len() - 1;

                let mut out_nodes = Vec::with_capacity(n);
                for src in 0..n {
                    let src_span = if src == card {
                        reduced
                    } else {
                        let slot = src - usize::from(src > card);
                        at(ag_rx, k * (n - 1) + slot, bytes)?
                    };
                    nodes.push(Node {
                        op: edma_copy_op(src_span, at(b.output, k * n + src, bytes)?, dtype.element())?,
                        after: vec![w1],
                    });
                    out_nodes.push(nodes.len() - 1);
                }
                prev = out_nodes;
            }
        }
    }

    plan.append_closing_nodes(card, &mut nodes, prev)?;
    Ok(ExchangeGraph {
        plan,
        nodes,
        buffers,
        reuse: vec![],
        kernels: used_kernels,
    })
}

/// Deterministic order-sensitive finite normal FP32/BF16 input pattern for reduction cases.
fn reduction_input_bytes(
    dtype: ReduceDtype,
    card: usize,
    step: usize,
    shard: usize,
    bytes: usize,
) -> Vec<u8> {
    match dtype {
        ReduceDtype::Fp32 => {
            let count = bytes / 4;
            let mut out = Vec::with_capacity(bytes);
            for i in 0..count {
                let bits = match (i, card) {
                    // Lane 0: order-sensitive cancellation (2^24 + -2^24) + 1.0 = 1.0
                    (0, 0) => 16_777_216.0_f32.to_bits(),
                    (0, 1) => (-16_777_216.0_f32).to_bits(),
                    (0, _) => (1.0 + step as f32).to_bits(),
                    // Lanes 1..2: exact RNE ties at 2^23
                    (1, 0) => 8_388_608.0_f32.to_bits(),
                    (1, 1) => 0.5_f32.to_bits(),
                    (1, _) => 0.0_f32.to_bits(),
                    (2, 0) => 8_388_609.0_f32.to_bits(),
                    (2, 1) => 0.5_f32.to_bits(),
                    (2, _) => 0.0_f32.to_bits(),
                    _ => {
                        let idx = (i.wrapping_mul(17) + card * 37 + step * 13 + shard * 23) % 127;
                        let v = (idx as f32) * 0.125 - 7.5 + (card as f32) * 0.0625;
                        v.to_bits()
                    }
                };
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        }
        ReduceDtype::Bf16 => {
            let count = bytes / 2;
            let mut out = Vec::with_capacity(bytes);
            for i in 0..count {
                let bits = match (i, card) {
                    // Lane 0: order-sensitive BF16 cancellation (256 + -256) + 1 = 1
                    (0, 0) => 0x4380,
                    (0, 1) => 0xc380,
                    (0, _) => f32_to_bf16_tpc(1.0 + (step % 4) as f32),
                    // Lanes 1..2: exact RNE ties at 256 / 258
                    (1, 0) => 0x4380,
                    (1, 1) => 0x3f80,
                    (1, _) => 0x0000,
                    (2, 0) => 0x4381,
                    (2, 1) => 0x3f80,
                    (2, _) => 0x0000,
                    _ => {
                        let idx = (i.wrapping_mul(13) + card * 29 + step * 11 + shard * 19) % 61;
                        let v = (idx as f32) * 0.25 - 7.5 + (card as f32) * 0.125;
                        f32_to_bf16_tpc(v)
                    }
                };
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        }
    }
}

fn upload_poison(s: &mut ExchangeSession, card: usize, buf: Span, deadline: Instant) -> Result<()> {
    let mut off = 0u64;
    while off < buf.bytes() {
        check_time(deadline)?;
        let len = (buf.bytes() - off).min(8 << 20);
        s.upload(card, buf.subspan(off, len)?, &vec![0xa5u8; len as usize])?;
        off += len;
    }
    Ok(())
}

fn prepare_live(
    s: &mut ExchangeSession,
    bufs: &[CaseBuffers],
    case: CollectiveCase,
    steps: usize,
    bytes: usize,
    deadline: Instant,
) -> Result<()> {
    let n = bufs.len();
    for (c, b) in bufs.iter().enumerate() {
        match case {
            CollectiveCase::Broadcast | CollectiveCase::SendRecv => {
                for k in 0..steps {
                    check_time(deadline)?;
                    s.upload(c, at(b.input, k, bytes as u64)?, &pattern(c, k, bytes))?;
                }
            }
            CollectiveCase::ReduceScatter(dtype) | CollectiveCase::AllReduceRsAg(dtype) => {
                for k in 0..steps {
                    for shard in 0..n {
                        check_time(deadline)?;
                        let data = reduction_input_bytes(dtype, c, k, shard, bytes);
                        s.upload(c, at(b.input, k * n + shard, bytes as u64)?, &data)?;
                    }
                }
            }
            CollectiveCase::AllReduceGather(dtype) | CollectiveCase::HwAdd(dtype) => {
                for k in 0..steps {
                    check_time(deadline)?;
                    let data = reduction_input_bytes(dtype, c, k, 0, bytes);
                    s.upload(c, at(b.input, k, bytes as u64)?, &data)?;
                }
            }
        }
        if !matches!(case, CollectiveCase::HwAdd(_)) {
            upload_poison(s, c, b.tx, deadline)?;
            upload_poison(s, c, b.rx, deadline)?;
        }
        if let Some(sp) = b.ag_tx {
            upload_poison(s, c, sp, deadline)?;
        }
        if let Some(sp) = b.ag_rx {
            upload_poison(s, c, sp, deadline)?;
        }
        upload_poison(s, c, b.output, deadline)?;
        upload_poison(s, c, b.ticks, deadline)?;
    }
    Ok(())
}

fn verify_and_measure_live(
    s: &mut ExchangeSession,
    bufs: &[CaseBuffers],
    cfg: &ProgExchangeConfig,
    case: CollectiveCase,
    bytes: usize,
    deadline: Instant,
) -> Result<()> {
    let n = bufs.len();
    let steps = cfg.steps as usize;
    let wire_steps = match case {
        CollectiveCase::AllReduceRsAg(_) | CollectiveCase::HwAdd(_) => 2 * steps,
        _ => steps,
    };

    for (c, b) in bufs.iter().enumerate() {
        match case {
            CollectiveCase::Broadcast => {
                for k in 0..steps {
                    check_time(deadline)?;
                    let root = k % n;
                    if c == root {
                        let rx_raw = s.download(c, at(b.rx, k, bytes as u64)?)?;
                        if rx_raw.iter().any(|&v| v != 0xa5) {
                            return Err(format!("broadcast root rx modified card={c} step={k}").into());
                        }
                        let out_raw = s.download(c, at(b.output, k, bytes as u64)?)?;
                        if out_raw.iter().any(|&v| v != 0xa5) {
                            return Err(format!("broadcast root output modified card={c} step={k}").into());
                        }
                    } else {
                        let got = s.download(c, at(b.output, k, bytes as u64)?)?;
                        let want = pattern(root, k, bytes);
                        if let Some(i) = got.iter().zip(&want).position(|(x, y)| x != y) {
                            return Err(format!(
                                "broadcast mismatch card={c} root={root} step={k} byte={i}"
                            )
                            .into());
                        }
                    }
                }
            }
            CollectiveCase::SendRecv => {
                for k in 0..steps {
                    check_time(deadline)?;
                    let transfers = send_recv_transfers_for_step(n, k, bufs, bytes as u64)?;
                    if let Some(t) = transfers.iter().find(|t| t.dst_card == c) {
                        let got = s.download(c, at(b.output, k, bytes as u64)?)?;
                        let want = pattern(t.src_card, k, bytes);
                        if let Some(i) = got.iter().zip(&want).position(|(x, y)| x != y) {
                            return Err(format!(
                                "send-recv mismatch card={c} src={} step={k} byte={i}",
                                t.src_card
                            )
                            .into());
                        }
                    } else {
                        let rx_raw = s.download(c, at(b.rx, k, bytes as u64)?)?;
                        let out_raw = s.download(c, at(b.output, k, bytes as u64)?)?;
                        if rx_raw.iter().any(|&v| v != 0xa5) || out_raw.iter().any(|&v| v != 0xa5) {
                            return Err(format!(
                                "send-recv inactive buffer modified card={c} step={k}"
                            )
                            .into());
                        }
                    }
                }
            }
            CollectiveCase::ReduceScatter(dtype) => {
                let rplan = FixedOrderReduce { dtype, inputs: n };
                for k in 0..steps {
                    check_time(deadline)?;
                    let shards: Vec<Vec<u8>> = (0..n)
                        .map(|src| reduction_input_bytes(dtype, src, k, c, bytes))
                        .collect();
                    let refs: Vec<&[u8]> = shards.iter().map(Vec::as_slice).collect();
                    let want = rplan.eval_shards(&refs)?;
                    let got = s.download(c, at(b.output, k, bytes as u64)?)?;
                    if let Some(i) = got.iter().zip(&want).position(|(x, y)| x != y) {
                        return Err(format!(
                            "{} mismatch card={c} step={k} byte={i}",
                            case.name()
                        )
                        .into());
                    }
                }
            }
            CollectiveCase::AllReduceGather(dtype) | CollectiveCase::HwAdd(dtype) => {
                let rplan = FixedOrderReduce { dtype, inputs: n };
                for k in 0..steps {
                    check_time(deadline)?;
                    let shards: Vec<Vec<u8>> = (0..n)
                        .map(|src| reduction_input_bytes(dtype, src, k, 0, bytes))
                        .collect();
                    let refs: Vec<&[u8]> = shards.iter().map(Vec::as_slice).collect();
                    let want = rplan.eval_shards(&refs)?;
                    let got = s.download(c, at(b.output, k, bytes as u64)?)?;
                    if let Some(i) = got.iter().zip(&want).position(|(x, y)| x != y) {
                        return Err(format!(
                            "{} mismatch card={c} step={k} byte={i}",
                            case.name()
                        )
                        .into());
                    }
                }
            }
            CollectiveCase::AllReduceRsAg(dtype) => {
                let rplan = FixedOrderReduce { dtype, inputs: n };
                for k in 0..steps {
                    for shard in 0..n {
                        check_time(deadline)?;
                        let shards: Vec<Vec<u8>> = (0..n)
                            .map(|src| reduction_input_bytes(dtype, src, k, shard, bytes))
                            .collect();
                        let refs: Vec<&[u8]> = shards.iter().map(Vec::as_slice).collect();
                        let want = rplan.eval_shards(&refs)?;
                        let got = s.download(c, at(b.output, k * n + shard, bytes as u64)?)?;
                        if let Some(i) = got.iter().zip(&want).position(|(x, y)| x != y) {
                            return Err(format!(
                                "{} mismatch card={c} step={k} shard={shard} byte={i}",
                                case.name()
                            )
                            .into());
                        }
                    }
                }
            }
        }

        let raw = s.download(c, b.ticks)?;
        let (deltas, gaps) = decode_card_clock_samples_with_gaps(&raw, wire_steps)?;
        let summary = CardClockStats::from_samples(&deltas, &gaps)?;
        let start = u32::from_le_bytes(raw[..4].try_into().unwrap());
        let end = u32::from_le_bytes(raw[(wire_steps - 1) * 256 + 128..][..4].try_into().unwrap());
        let span = end.wrapping_sub(start);
        if span == 0 || span > 50_000_000 {
            return Err("invalid collective chain duration".into());
        }
        let label = format!("mod{}_{}_{}B", cfg.modules[c], case.name(), bytes);
        println!("{}", summary.format_lines(&label));
        println!(
            "CASE {label} steps={steps} wire_steps={wire_steps} chain_ticks={span} mismatches=0"
        );
    }
    Ok(())
}

fn check_collective_pages(config: DagConfig, pages: &[usize]) -> Result<()> {
    // Account for 3 staged 64 KiB TPC kernels (copy + fp32 reduce + bf16 reduce)
    // in addition to the local control program and slot-0 replacement.
    let shared_bytes = config
        .shared_bytes
        .checked_add(session::COMMAND_POOL)
        .ok_or("shared capacity overflow")?;
    let max_pages = pages.iter().copied().max().unwrap_or(0);
    let reserved = 3 * KERNEL_BYTES + 4096 + (max_pages as u64) * 2 * 4096;
    if reserved > shared_bytes {
        return Err(format!(
            "collectives need {reserved} B shared space (3 kernels + 2x{max_pages} pages), limit {shared_bytes} B"
        )
        .into());
    }
    Ok(())
}

/// Run the opt-in multi-card collectives suite (`broadcast`, `send_recv`, `reduce_scatter`,
/// and bit-exact fixed-order FP32/BF16 `all_reduce`) across 2..=4 cards by default.
pub fn run_collectives(cfg: ProgExchangeConfig, pattern: CollectivePattern) -> Result<u8> {
    ExchangeScale::Standard.run_collectives(cfg, pattern)
}

impl ExchangeScale {
    /// Run the opt-in multi-card collectives suite at the selected scale
    /// (`Standard` for 2..=4 cards; `QualifyFiveToEight` for 5..=8 cards).
    pub fn run_collectives(
        self,
        cfg: ProgExchangeConfig,
        pattern: CollectivePattern,
    ) -> Result<u8> {
        if cfg.mode != ExchangeMode::AllToAll
            || !cfg.wait_armed
            || cfg.pace_us != 0
            || cfg.prog_sha.is_some()
        {
            return Err(
                "collectives require all-to-all mode, pre-arm, pinned firmware, and zero pacing"
                    .into(),
            );
        }
        if pattern.hardware_add() && cfg.modules.len() != 2 {
            return Err("hardware ADD requires exactly two cards".into());
        }
        let cases = pattern.cases();
        let two_steps = cases
            .iter()
            .any(|c| matches!(c, CollectiveCase::AllReduceRsAg(_) | CollectiveCase::HwAdd(_)));
        let max_steps = if two_steps {
            PROG_MAX_EXCHANGES / 2
        } else {
            PROG_MAX_EXCHANGES
        };
        if cfg.steps == 0 || cfg.steps > max_steps {
            return Err(format!(
                "collectives --steps {} out of range (1..={max_steps})",
                cfg.steps
            )
            .into());
        }
        if cfg.sizes.is_empty()
            || cfg
                .sizes
                .iter()
                .any(|&b| !(256..=MAX_EXCHANGE_BYTES).contains(&b) || !b.is_multiple_of(256))
        {
            return Err(format!(
                "collectives sizes must be positive 256-byte multiples up to {MAX_EXCHANGE_BYTES}"
            )
            .into());
        }
        // Validate topology, module uniqueness, ownership policy, and scale admission.
        ProgExchangePlan::build_for_scale(
            &ProgExchangeConfig {
                sizes: vec![4096],
                steps: cfg.steps,
                ..cfg.clone()
            },
            self,
        )?;

        let n = cfg.modules.len();
        let max_size = u64::from(*cfg.sizes.iter().max().unwrap());
        let wire = cases
            .iter()
            .map(|c| c.wire_bytes(n, cfg.steps, max_size))
            .max()
            .unwrap()
            .next_multiple_of(4096);
        let data = cases
            .iter()
            .map(|c| c.data_bytes(n, cfg.steps, max_size))
            .max()
            .unwrap()
            .next_multiple_of(1 << 20);
        let budget =
            u32::try_from(wire).map_err(|_| "collectives wire buffers exceed 32-bit lease")?;
        let config = DagConfig {
            hbm_bytes: data + (1 << 20),
            ..Default::default()
        };
        DagSession::check_exchange_capacity(config, budget, false, self)?;

        // Authenticate all 3 native TPC kernels offline before opening any device.
        let copy_text = COPY.emit()?;
        let copy_kernel = COPY.authenticate(Kernel::binary(&copy_text)?)?;
        let fp32_plan = FixedOrderReduce::fp32(n);
        let fp32_text = fp32_plan.emit()?;
        let fp32_kernel = fp32_plan.authenticate(Kernel::binary(&fp32_text)?)?;
        let bf16_plan = FixedOrderReduce::bf16(n);
        let bf16_text = bf16_plan.emit()?;
        let bf16_kernel = bf16_plan.authenticate(Kernel::binary(&bf16_text)?)?;
        let kernels = Kernels {
            copy: &copy_kernel,
            fp32: &fp32_kernel,
            bf16: &bf16_kernel,
            fp32_plan,
            bf16_plan,
        };

        let deadline = Instant::now() + Duration::from_secs(cfg.timeout_secs);

        // Offline pre-check & dry-run lowering over every (case, size) combination.
        {
            let wire_alloc = Arena::hbm(0x1001_6001_8000_0000, wire + session::PREFIX)?.backing();
            let wire_mem = ExchangeMemory::offline_for_cards(wire_alloc, n)?;
            let data_span = Arena::hbm(0x1001_6008_0000_0000, data)?.backing();
            let code_pool = Arena::hbm(0x1001_6000_5400_0000, 3 * KERNEL_BYTES)?.backing();
            let p = CardPlacement {
                wire: wire_mem,
                data: data_span,
                code_copy: code_pool.subspan(0, KERNEL_BYTES)?,
                code_fp32: code_pool.subspan(KERNEL_BYTES, KERNEL_BYTES)?,
                code_bf16: code_pool.subspan(2 * KERNEL_BYTES, KERNEL_BYTES)?,
            };
            let placement = vec![p; n];
            let memory: Vec<_> = placement.iter().map(|x| x.wire).collect();
            let cmd = session::model::commands(n)?;
            let mut page_counts = Vec::new();

            for &case in cases {
                for &bytes in &cfg.sizes {
                    let bufs = placement
                        .iter()
                        .map(|&pl| CaseBuffers::new(pl, case, n, cfg.steps, bytes))
                        .collect::<Result<Vec<_>>>()?;
                    let plan = build_plan(&cfg.modules, &memory, &bufs, case, cfg.steps, bytes)?;
                    // Verify every active port's WtdDesc table builds and CRCs cleanly.
                    for port in plan.ports().iter().filter(|pt| pt.active_exchanges > 0) {
                        let (descs, crc) =
                            plan.build_port_descs(port.src_card, port.dst_card, port.sub_nic)?;
                        if descs.len() as u32 != port.active_exchanges || crc == 0 {
                            return Err("collective port descriptor table mismatch".into());
                        }
                    }
                    let graphs = (0..n)
                        .map(|c| {
                            build_graph(
                                &plan,
                                c,
                                case,
                                cfg.steps as usize,
                                u64::from(bytes),
                                placement[c],
                                &bufs,
                                &kernels,
                            )
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let mut replay_dags = Vec::new();
                    for (c, g) in graphs.iter().enumerate() {
                        let dag = g.compile_in(
                            c,
                            memory[c],
                            cmd,
                            placement[c].data,
                            code_pool,
                            false,
                        )?;
                        let pages = dag.command_pages();
                        page_counts.push(pages);
                        if cfg.dry_run {
                            let windows = dag.exchange_window_increments(128)?.len();
                            let lanes = plan.steps()[usize::from(pattern.hardware_add())].active_lanes;
                            println!(
                                "DRY_RUN collective={} card={} bytes={bytes} steps={} wire_steps={} lanes={lanes:#x} credits={} digest={:016x} windows={windows} pages={pages}",
                                case.name(),
                                cfg.modules[c],
                                cfg.steps,
                                plan.total_exchange_count(),
                                dag.increments(),
                                plan.schedule_digest()
                            );
                            if pattern.hardware_add() {
                                replay_dags.push(dag);
                            }
                        }
                    }
                    if cfg.dry_run && let CollectiveCase::HwAdd(dtype) = case {
                        hw_reduce::replay(&graphs, &replay_dags, &memory, &bufs, dtype, bytes as usize)?;
                    }
                }
            }
            check_collective_pages(config, &page_counts)?;
            let _ = placement[0].code_envelope();
            if cfg.dry_run {
                println!(
                    "DRY_RUN pattern={} cases={} sizes={:?} tables_MiB={} command_pool_MiB={} lease_B={} kernels=3 resident_pages=checked",
                    pattern.as_str(),
                    cases.len(),
                    cfg.sizes,
                    self.table_bytes() >> 20,
                    session::COMMAND_POOL >> 20,
                    wire + session::PREFIX,
                );
                return Ok(EXIT_PASS);
            }
        }

        // Live silicon path: exclusive open, pre-join local control, join, stage reduction
        // kernels, interleave local controls around every (pattern, size) case, bit-exact
        // checks, clean drain, and post-close health check.
        joined(
            &cfg,
            "collectives",
            budget,
            (config, self),
            deadline,
            false,
            |session, local| {
                let mut placement = Vec::with_capacity(n);
                for (c, work) in local.iter().enumerate() {
                    check_time(deadline)?;
                    let data_buf = session.alloc_hbm(c, data)?;
                    let code_fp32 = session.stage_kernel(c, &fp32_kernel)?;
                    let code_bf16 = session.stage_kernel(c, &bf16_kernel)?;
                    placement.push(CardPlacement {
                        wire: session.memory()[c],
                        data: data_buf.span(),
                        code_copy: work.code.span(),
                        code_fp32: code_fp32.span(),
                        code_bf16: code_bf16.span(),
                    });
                }
                let memory: Vec<_> = placement.iter().map(|x| x.wire).collect();

                for &case in cases {
                    for &bytes in &cfg.sizes {
                        for (c, work) in local.iter_mut().enumerate() {
                            work.run_joined(session, c)?;
                        }
                        check_time(deadline)?;
                        let bufs = placement
                            .iter()
                            .map(|&pl| CaseBuffers::new(pl, case, n, cfg.steps, bytes))
                            .collect::<Result<Vec<_>>>()?;
                        let plan =
                            build_plan(&cfg.modules, &memory, &bufs, case, cfg.steps, bytes)?;
                        let graphs = (0..n)
                            .map(|c| {
                                build_graph(
                                    &plan,
                                    c,
                                    case,
                                    cfg.steps as usize,
                                    u64::from(bytes),
                                    placement[c],
                                    &bufs,
                                    &kernels,
                                )
                            })
                            .collect::<Result<Vec<_>>>()?;
                        prepare_live(session, &bufs, case, cfg.steps as usize, bytes as usize, deadline)?;
                        check_time(deadline)?;
                        session.register(0, &graphs)?;
                        check_time(deadline)?;
                        session.run(0)?;
                        for (module, stats) in cfg.modules.iter().zip(session.queue_stats()) {
                            println!(
                                "QUEUE mod={module} collective={} bytes={bytes} windows={} empty_refills={} peak_credits={} peak_bytes={}",
                                case.name(),
                                stats.submissions,
                                stats.empty_refills,
                                stats.peak_credits,
                                stats.peak_ring_bytes
                            );
                        }
                        verify_and_measure_live(
                            session,
                            &bufs,
                            &cfg,
                            case,
                            bytes as usize,
                            deadline,
                        )?;
                        check_time(deadline)?;
                    }
                }
                for (c, work) in local.iter_mut().enumerate() {
                    work.run_joined(session, c)?;
                }
                println!(
                    "LOCAL cards={} runs_per_card={} mismatches=0",
                    local.len(),
                    local[0].runs
                );
                Ok(())
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collectives_dry_run_accepts_full_issue_175_size_sweep_on_2_4_and_8_cards() -> Result<()> {
        for (mods, scale) in [
            (vec![0, 1], ExchangeScale::Standard),
            (vec![0, 1, 2, 3], ExchangeScale::Standard),
            (vec![0, 1, 2, 3, 4, 5, 6, 7], ExchangeScale::QualifyFiveToEight),
        ] {
            let cfg = ProgExchangeConfig {
                mode: ExchangeMode::AllToAll,
                modules: mods,
                sizes: COLLECTIVES_DEFAULT_SIZES.to_vec(),
                steps: COLLECTIVES_DEFAULT_STEPS,
                dry_run: true,
                ..Default::default()
            };
            assert_eq!(scale.run_collectives(cfg, CollectivePattern::All)?, EXIT_PASS);
        }
        Ok(())
    }

    #[test]
    fn collectives_runner_graphs_replay_bit_exact_across_all_eight_cases() -> Result<()> {
        let copy_text = COPY.emit()?;
        let copy_kernel = COPY.authenticate(Kernel::binary(&copy_text)?)?;

        for n in [2usize, 4] {
            let modules: Vec<u8> = (0..n as u8).collect();
            let fp32_plan = FixedOrderReduce::fp32(n);
            let fp32_text = fp32_plan.emit()?;
            let fp32_kernel = fp32_plan.authenticate(Kernel::binary(&fp32_text)?)?;
            let bf16_plan = FixedOrderReduce::bf16(n);
            let bf16_text = bf16_plan.emit()?;
            let bf16_kernel = bf16_plan.authenticate(Kernel::binary(&bf16_text)?)?;
            let kernels = Kernels {
                copy: &copy_kernel,
                fp32: &fp32_kernel,
                bf16: &bf16_kernel,
                fp32_plan,
                bf16_plan,
            };

            let steps = 3usize;
            let bytes = 512u32;
            let b = u64::from(bytes);
            let alloc = Arena::hbm(0x1001_6001_8000_0000, 16 << 20)?.backing();
            let m = ExchangeMemory::offline_for_cards(alloc, n)?;
            let code_copy = m.hbm.subspan(0, KERNEL_BYTES)?;
            let code_fp32 = m.hbm.subspan(KERNEL_BYTES, KERNEL_BYTES)?;
            let code_bf16 = m.hbm.subspan(2 * KERNEL_BYTES, KERNEL_BYTES)?;
            let wire_part = m.hbm.subspan(3 * KERNEL_BYTES, 4 << 20)?;
            let data_part = m.hbm.subspan(3 * KERNEL_BYTES + (4 << 20), 4 << 20)?;
            let p = CardPlacement {
                wire: ExchangeMemory { hbm: wire_part, ..m },
                data: data_part,
                code_copy,
                code_fp32,
                code_bf16,
            };
            let placement = vec![p; n];
            let memory = vec![m; n];
            let range = |s: Span| {
                let start = (s.address() - m.hbm.address()) as usize;
                start..start + s.bytes() as usize
            };

            for &case in CollectivePattern::All.cases() {
                let bufs = placement
                    .iter()
                    .map(|&pl| CaseBuffers::new(pl, case, n, steps as u32, bytes))
                    .collect::<Result<Vec<_>>>()?;
                let plan = build_plan(&modules, &memory, &bufs, case, steps as u32, bytes)?;
                let graphs = (0..n)
                    .map(|c| build_graph(&plan, c, case, steps, b, placement[c], &bufs, &kernels))
                    .collect::<Result<Vec<_>>>()?;

                let mut images = vec![vec![0xa5u8; m.hbm.bytes() as usize]; n];
                for (c, buf) in bufs.iter().enumerate() {
                    match case {
                        CollectiveCase::Broadcast | CollectiveCase::SendRecv => {
                            for k in 0..steps {
                                images[c][range(at(buf.input, k, b)?)]
                                    .copy_from_slice(&pattern(c, k, bytes as usize));
                            }
                        }
                        CollectiveCase::ReduceScatter(dtype)
                        | CollectiveCase::AllReduceRsAg(dtype) => {
                            for k in 0..steps {
                                for shard in 0..n {
                                    let raw = reduction_input_bytes(dtype, c, k, shard, bytes as usize);
                                    images[c][range(at(buf.input, k * n + shard, b)?)]
                                        .copy_from_slice(&raw);
                                }
                            }
                        }
                        CollectiveCase::AllReduceGather(dtype) | CollectiveCase::HwAdd(dtype) => {
                            for k in 0..steps {
                                let raw = reduction_input_bytes(dtype, c, k, 0, bytes as usize);
                                images[c][range(at(buf.input, k, b)?)].copy_from_slice(&raw);
                            }
                        }
                    }
                }

                ExchangeGraph::replay(&graphs, &memory, &mut images)?;

                for (c, buf) in bufs.iter().enumerate() {
                    match case {
                        CollectiveCase::Broadcast => {
                            for k in 0..steps {
                                let root = k % n;
                                if c == root {
                                    assert!(images[c][range(at(buf.rx, k, b)?)].iter().all(|&v| v == 0xa5));
                                    assert!(images[c][range(at(buf.output, k, b)?)].iter().all(|&v| v == 0xa5));
                                } else {
                                    assert_eq!(
                                        images[c][range(at(buf.output, k, b)?)],
                                        pattern(root, k, bytes as usize)
                                    );
                                }
                            }
                        }
                        CollectiveCase::SendRecv => {
                            for k in 0..steps {
                                let transfers = send_recv_transfers_for_step(n, k, &bufs, b)?;
                                if let Some(t) = transfers.iter().find(|t| t.dst_card == c) {
                                    assert_eq!(
                                        images[c][range(at(buf.output, k, b)?)],
                                        pattern(t.src_card, k, bytes as usize)
                                    );
                                } else {
                                    assert!(images[c][range(at(buf.rx, k, b)?)].iter().all(|&v| v == 0xa5));
                                    assert!(images[c][range(at(buf.output, k, b)?)].iter().all(|&v| v == 0xa5));
                                }
                            }
                        }
                        CollectiveCase::ReduceScatter(dtype) => {
                            let rplan = FixedOrderReduce { dtype, inputs: n };
                            for k in 0..steps {
                                let shards: Vec<Vec<u8>> = (0..n)
                                    .map(|src| reduction_input_bytes(dtype, src, k, c, bytes as usize))
                                    .collect();
                                let refs: Vec<&[u8]> = shards.iter().map(Vec::as_slice).collect();
                                let want = rplan.eval_shards(&refs)?;
                                assert_eq!(images[c][range(at(buf.output, k, b)?)], want);
                            }
                        }
                        CollectiveCase::AllReduceGather(dtype) | CollectiveCase::HwAdd(dtype) => {
                            let rplan = FixedOrderReduce { dtype, inputs: n };
                            for k in 0..steps {
                                let shards: Vec<Vec<u8>> = (0..n)
                                    .map(|src| reduction_input_bytes(dtype, src, k, 0, bytes as usize))
                                    .collect();
                                let refs: Vec<&[u8]> = shards.iter().map(Vec::as_slice).collect();
                                let want = rplan.eval_shards(&refs)?;
                                assert_eq!(images[c][range(at(buf.output, k, b)?)], want);
                            }
                        }
                        CollectiveCase::AllReduceRsAg(dtype) => {
                            let rplan = FixedOrderReduce { dtype, inputs: n };
                            for k in 0..steps {
                                for shard in 0..n {
                                    let shards: Vec<Vec<u8>> = (0..n)
                                        .map(|src| {
                                            reduction_input_bytes(dtype, src, k, shard, bytes as usize)
                                        })
                                        .collect();
                                    let refs: Vec<&[u8]> = shards.iter().map(Vec::as_slice).collect();
                                    let want = rplan.eval_shards(&refs)?;
                                    assert_eq!(images[c][range(at(buf.output, k * n + shard, b)?)], want);
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn collectives_refuses_invalid_inputs_offline() {
        let base = ProgExchangeConfig {
            mode: ExchangeMode::AllToAll,
            modules: vec![0, 1],
            sizes: vec![2048],
            steps: 2,
            dry_run: true,
            ..Default::default()
        };
        assert!(CollectivePattern::parse("bogus").is_err());
        assert!(run_collectives(ProgExchangeConfig { mode: ExchangeMode::OneWay, ..base.clone() }, CollectivePattern::All).is_err());
        assert!(run_collectives(ProgExchangeConfig { sizes: vec![257], ..base.clone() }, CollectivePattern::All).is_err());
        assert!(run_collectives(ProgExchangeConfig { sizes: vec![MAX_EXCHANGE_BYTES + 256], ..base.clone() }, CollectivePattern::All).is_err());
        assert!(run_collectives(ProgExchangeConfig { steps: 257, ..base.clone() }, CollectivePattern::All).is_err());
        assert!(run_collectives(ProgExchangeConfig { modules: vec![0, 1, 2, 3, 4], ..base }, CollectivePattern::All).is_err());
    }
}
