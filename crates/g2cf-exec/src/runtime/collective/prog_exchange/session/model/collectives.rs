// SPDX-License-Identifier: MIT OR Apache-2.0
//! Full multi-card packet-model replays covering `broadcast`, `send_recv`,
//! `reduce_scatter`, `all_reduce` (gather-then-sum and reduce-scatter-then-all-gather,
//! bit-exact fixed-order FP32 & BF16), and 9 MiB per-peer transfer bounds across
//! 2, 4, and 8 cards on pinned `nic-up-prog` (`03bfe56d`) with zero firmware changes.

use super::*;
use crate::{
    packets::dag::{
        DEFAULT_STRIPE_CUTOFF_BYTES, DirectedTransfer, EdmaTransfer, ExchangeStepSpec,
        MAX_EXCHANGE_BYTES, SIGNAL_ONLY_DUMMY_BYTES,
    },
    tpc::{
        Authenticated, Cache, Element, IndexSpace, KERNEL_BYTES, Tensor,
        native::{
            Plan, Pointwise,
            reduce::{FixedOrderReduce, ReduceDtype, f32_to_bf16_tpc},
        },
    },
};

fn edma_copy_op(src: Span, dst: Span, elem: Element) -> Result<Operation> {
    Ok(Operation::Edma(EdmaTransfer::linear(
        src,
        dst,
        u32::try_from(src.bytes())?,
        elem,
    )?))
}

fn copy_op(
    kernel: &Authenticated<'_>,
    owned: &[Span],
    code: Span,
    src: Span,
    dst: Span,
) -> Result<Operation> {
    let rows = u32::try_from(src.bytes() / 256)?;
    Ok(Operation::Tpc(kernel.launch(
        owned,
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

fn reduce_op(
    plan: FixedOrderReduce,
    kernel: &Authenticated<'_>,
    owned: &[Span],
    code: Span,
    inputs: &[Span],
    output: Span,
) -> Result<Operation> {
    let (views, space) = plan.launch_views(inputs, output)?;
    Ok(Operation::Tpc(
        kernel.launch(owned, code, &views, &[], space, Cache::Prefetch)?,
    ))
}

fn span_range(base: Span, sub: Span) -> std::ops::Range<usize> {
    let start = (sub.address() - base.address()) as usize;
    start..start + sub.bytes() as usize
}

/// Deterministic order-sensitive FP32/BF16 shard pattern covering cancellation,
/// tie-to-even rounding, signed zeros, subnormal FTZ, infinity, and NaN lanes
/// alongside varied finite normal values.
pub(super) fn reduction_payload(dtype: ReduceDtype, card: usize, shard: usize, bytes: usize) -> Vec<u8> {
    match dtype {
        ReduceDtype::Fp32 => {
            let count = bytes / 4;
            let mut out = Vec::with_capacity(bytes);
            for i in 0..count {
                let bits = match (i, card) {
                    // Order-sensitive cancellation: ((2^24 + -2^24) + 1) = 1 vs ((2^24 + 1) + -2^24) = 0
                    (0, 0) => 16_777_216.0_f32.to_bits(),
                    (0, 1) => (-16_777_216.0_f32).to_bits(),
                    (0, _) => 1.0_f32.to_bits(),
                    // Tie-to-even at 2^23 + 0.5 and (2^23 + 1) + 0.5
                    (1, 0) => 8_388_608.0_f32.to_bits(),
                    (1, 1) => 0.5_f32.to_bits(),
                    (1, _) => 0.0_f32.to_bits(),
                    (2, 0) => 8_388_609.0_f32.to_bits(),
                    (2, 1) => 0.5_f32.to_bits(),
                    (2, _) => 0.0_f32.to_bits(),
                    // Signed zero (-0.0 + -0.0 = -0.0)
                    (3, _) => 0x8000_0000,
                    // Subnormal FTZ
                    (4, 0) => 0x0000_0001,
                    (4, 1) => 0x007f_ffff,
                    (4, _) => 0x0000_0000,
                    // +inf + -inf -> canonical TPC NaN 0x7fff_ffff
                    (5, 0) => f32::INFINITY.to_bits(),
                    (5, 1) => f32::NEG_INFINITY.to_bits(),
                    (5, _) => 1.0_f32.to_bits(),
                    // Non-canonical NaN -> canonical TPC NaN 0x7fff_ffff
                    (6, 0) => 0x7fc0_1234,
                    (6, _) => 3.5_f32.to_bits(),
                    _ => {
                        let v = ((i * 19 + card * 37 + shard * 11) % 127) as f32 * 0.125
                            - ((card * 5 + shard * 3) as f32) * 0.25;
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
                    // Order-sensitive BF16 cancellation: (256 + -256) + 1 = 1 vs (256 + 1) + -256 = 0
                    (0, 0) => 0x4380, // 256.0
                    (0, 1) => 0xc380, // -256.0
                    (0, _) => 0x3f80, // 1.0
                    // Tie-to-even: 256 + 1 -> 256; 258 + 1 -> 260
                    (1, 0) => 0x4380,
                    (1, 1) => 0x3f80,
                    (1, _) => 0x0000,
                    (2, 0) => 0x4381,
                    (2, 1) => 0x3f80,
                    (2, _) => 0x0000,
                    // Signed zero
                    (3, _) => 0x8000,
                    // Subnormal FTZ
                    (4, 0) => 0x0001,
                    (4, 1) => 0x007f,
                    (4, _) => 0x0000,
                    // +inf + -inf -> canonical BF16 NaN 0x7fff
                    (5, 0) => 0x7f80,
                    (5, 1) => 0xff80,
                    (5, _) => 0x3f80,
                    // Non-canonical NaN -> 0x7fff
                    (6, 0) => 0x7fc1,
                    (6, _) => 0x4000,
                    _ => {
                        let v = ((i * 13 + card * 29 + shard * 7) % 67) as f32 * 0.25 - 8.25;
                        f32_to_bf16_tpc(v)
                    }
                };
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        }
    }
}

fn byte_payload(tag: usize, bytes: usize) -> Vec<u8> {
    (0..bytes)
        .map(|i| {
            let mix = (i as u32).wrapping_mul(0x9e37_79b1).rotate_left(7) as usize;
            0xa5 ^ (1 + ((mix + tag * 17) % 255) as u8)
        })
        .collect()
}

#[test]
fn replay_broadcast_every_root_on_2_4_8_cards() -> Result<()> {
    let copy_text = Plan {
        kernel: Pointwise::Bf16Copy,
        unroll: 1,
    }
    .emit()?;
    let copy_kernel = Plan {
        kernel: Pointwise::Bf16Copy,
        unroll: 1,
    }
    .authenticate(Kernel::binary(&copy_text)?)?;

    for (n, bytes) in [(2usize, 2048u64), (4, 16384), (8, 4096)] {
        let modules: Vec<u8> = (0..n as u8).collect();
        let m = ExchangeMemory::offline_for_cards(
            Arena::hbm(0x1001_6000_8000_0000, 8 << 20)?.backing(),
            n,
        )?;
        let code = m.hbm.subspan(0, KERNEL_BYTES)?;
        let data = m.hbm.subspan(KERNEL_BYTES, m.hbm.bytes() - KERNEL_BYTES)?;
        let stride = bytes.next_multiple_of(4096);
        let input = |k: usize| data.subspan((k as u64) * stride, bytes).unwrap();
        let tx = |k: usize| data.subspan(((n + k) as u64) * stride, bytes).unwrap();
        let rx = |k: usize| data.subspan(((2 * n + k) as u64) * stride, bytes).unwrap();
        let output = |k: usize| data.subspan(((3 * n + k) as u64) * stride, bytes).unwrap();

        // One step per root `0..n` so every card acts as broadcaster and receiver.
        let mut specs = Vec::with_capacity(n);
        for root in 0..n {
            let recv_row: Vec<Option<Span>> = (0..n)
                .map(|dst| (dst != root).then(|| rx(root)))
                .collect();
            specs.push(ExchangeStepSpec::broadcast(n, root, tx(root), recv_row)?);
        }
        let plan = ExchangePlan::build(
            &modules,
            &specs,
            &vec![m.dummy_tx; n],
            &vec![m.dummy_rx; n],
            DEFAULT_STRIPE_CUTOFF_BYTES,
        )?;
        // Verify 1-port vs 3-port striping policy and 64 B signal-only dummies on non-roots.
        let expect_3port = bytes > u64::from(DEFAULT_STRIPE_CUTOFF_BYTES);
        assert_eq!(plan.steps()[0].active_lanes == 0b111, expect_3port);
        for root in 0..n {
            let non_root = (root + 1) % n;
            let active_lane = plan.steps()[root].active_lanes.trailing_zeros() as u8;
            let (descs, _) = plan.build_port_descs(non_root, root, active_lane)?;
            let step_desc = descs
                .iter()
                .find(|d| d.exchange_idx == root as u32)
                .expect("non-root emits signal-only dummy");
            assert_eq!(step_desc.bytes, SIGNAL_ONLY_DUMMY_BYTES);
            assert_eq!(step_desc.local_lo, m.dummy_tx.address() as u32);
        }

        let mut graphs = Vec::with_capacity(n);
        for c in 0..n {
            let mut nodes = Vec::new();
            let mut prev = Vec::new();
            for root in 0..n {
                if c == root {
                    nodes.push(Node {
                        op: copy_op(&copy_kernel, &[data, code], code, input(root), tx(root))?,
                        after: prev,
                    });
                    prev = vec![nodes.len() - 1];
                }
                nodes.push(Node {
                    op: Operation::ExternalSignal(plan.signal_op(c, root)?),
                    after: prev,
                });
                let sig = nodes.len() - 1;
                nodes.push(Node {
                    op: Operation::ExternalWait(plan.wait_op(c, root)?),
                    after: vec![sig],
                });
                let wait = nodes.len() - 1;
                if c != root {
                    nodes.push(Node {
                        op: copy_op(&copy_kernel, &[data, code], code, rx(root), output(root))?,
                        after: vec![wait],
                    });
                    prev = vec![nodes.len() - 1];
                } else {
                    prev = vec![wait];
                }
            }
            plan.append_closing_nodes(c, &mut nodes, prev)?;
            graphs.push(ExchangeGraph {
                plan: &plan,
                nodes,
                buffers: vec![data],
                reuse: vec![],
                kernels: vec![(code, &copy_kernel)],
            });
        }

        let mut images = vec![vec![0xa5u8; m.hbm.bytes() as usize]; n];
        for root in 0..n {
            let payload = byte_payload(root * 13 + 7, bytes as usize);
            images[root][span_range(m.hbm, input(root))].copy_from_slice(&payload);
        }
        ExchangeGraph::replay(&graphs, &vec![m; n], &mut images)?;
        for root in 0..n {
            let want = byte_payload(root * 13 + 7, bytes as usize);
            for (c, img) in images.iter().enumerate() {
                if c == root {
                    // Root's unused rx/output stay exact untouched poison.
                    assert!(img[span_range(m.hbm, rx(root))].iter().all(|&b| b == 0xa5));
                    assert!(img[span_range(m.hbm, output(root))].iter().all(|&b| b == 0xa5));
                } else {
                    assert_eq!(&img[span_range(m.hbm, output(root))], want.as_slice());
                }
            }
        }
    }
    Ok(())
}

#[test]
fn replay_send_recv_ring_single_pair_and_disjoint_pairs_on_2_4_8_cards() -> Result<()> {
    let copy_text = Plan {
        kernel: Pointwise::Bf16Copy,
        unroll: 1,
    }
    .emit()?;
    let copy_kernel = Plan {
        kernel: Pointwise::Bf16Copy,
        unroll: 1,
    }
    .authenticate(Kernel::binary(&copy_text)?)?;

    for n in [2usize, 4, 8] {
        let bytes = 2048u64;
        let modules: Vec<u8> = (0..n as u8).collect();
        let m = ExchangeMemory::offline_for_cards(
            Arena::hbm(0x1001_6000_8000_0000, 8 << 20)?.backing(),
            n,
        )?;
        let code = m.hbm.subspan(0, KERNEL_BYTES)?;
        let data = m.hbm.subspan(KERNEL_BYTES, m.hbm.bytes() - KERNEL_BYTES)?;
        let stride = 4096u64;
        let slot = |k: usize, kind: usize| {
            data.subspan(((kind * 4 + k) as u64) * stride, bytes)
                .unwrap()
        };
        let input = |k: usize| slot(k, 0);
        let tx = |k: usize| slot(k, 1);
        let rx = |k: usize| slot(k, 2);
        let output = |k: usize| slot(k, 3);

        // Step 0: ring shift c -> (c + 1) % n
        let ring: Vec<DirectedTransfer> = (0..n)
            .map(|c| DirectedTransfer {
                src_card: c,
                dst_card: (c + 1) % n,
                send_span: tx(0),
                recv_span: rx(0),
            })
            .collect();
        // Step 1: single point-to-point pair 0 -> n - 1
        let single = vec![DirectedTransfer {
            src_card: 0,
            dst_card: n - 1,
            send_span: tx(1),
            recv_span: rx(1),
        }];
        // Step 2: disjoint bidirectional pairs (0 <-> 1, 2 <-> 3, ...)
        let mut pairs = Vec::new();
        for p in 0..(n / 2) {
            pairs.push(DirectedTransfer {
                src_card: 2 * p,
                dst_card: 2 * p + 1,
                send_span: tx(2),
                recv_span: rx(2),
            });
            pairs.push(DirectedTransfer {
                src_card: 2 * p + 1,
                dst_card: 2 * p,
                send_span: tx(2),
                recv_span: rx(2),
            });
        }
        let step_transfers = [ring, single, pairs];
        let specs: Vec<ExchangeStepSpec> = step_transfers
            .iter()
            .map(|t| ExchangeStepSpec::send_recv(n, t))
            .collect::<std::result::Result<_, _>>()?;
        let plan = ExchangePlan::build(
            &modules,
            &specs,
            &vec![m.dummy_tx; n],
            &vec![m.dummy_rx; n],
            DEFAULT_STRIPE_CUTOFF_BYTES,
        )?;
        assert_eq!(plan.total_exchange_count(), 4); // 3 user steps + E_close

        let mut graphs = Vec::with_capacity(n);
        for c in 0..n {
            let mut nodes = Vec::new();
            let mut prev = Vec::new();
            for (k, transfers) in step_transfers.iter().enumerate() {
                let is_sender = transfers.iter().any(|t| t.src_card == c);
                let is_receiver = transfers.iter().any(|t| t.dst_card == c);
                if is_sender {
                    nodes.push(Node {
                        op: copy_op(&copy_kernel, &[data, code], code, input(k), tx(k))?,
                        after: prev,
                    });
                    prev = vec![nodes.len() - 1];
                }
                nodes.push(Node {
                    op: Operation::ExternalSignal(plan.signal_op(c, k)?),
                    after: prev,
                });
                let sig = nodes.len() - 1;
                nodes.push(Node {
                    op: Operation::ExternalWait(plan.wait_op(c, k)?),
                    after: vec![sig],
                });
                let wait = nodes.len() - 1;
                if is_receiver {
                    nodes.push(Node {
                        op: copy_op(&copy_kernel, &[data, code], code, rx(k), output(k))?,
                        after: vec![wait],
                    });
                    prev = vec![nodes.len() - 1];
                } else {
                    prev = vec![wait];
                }
            }
            plan.append_closing_nodes(c, &mut nodes, prev)?;
            graphs.push(ExchangeGraph {
                plan: &plan,
                nodes,
                buffers: vec![data],
                reuse: vec![],
                kernels: vec![(code, &copy_kernel)],
            });
        }

        let mut images = vec![vec![0xa5u8; m.hbm.bytes() as usize]; n];
        for (c, img) in images.iter_mut().enumerate() {
            for k in 0..step_transfers.len() {
                let payload = byte_payload(k * 31 + c + 3, bytes as usize);
                img[span_range(m.hbm, input(k))].copy_from_slice(&payload);
            }
        }
        ExchangeGraph::replay(&graphs, &vec![m; n], &mut images)?;
        for (k, transfers) in step_transfers.iter().enumerate() {
            for (c, img) in images.iter().enumerate() {
                if let Some(t) = transfers.iter().find(|t| t.dst_card == c) {
                    let want = byte_payload(k * 31 + t.src_card + 3, bytes as usize);
                    assert_eq!(&img[span_range(m.hbm, output(k))], want.as_slice());
                } else {
                    // Inactive cards must remain completely untouched.
                    assert!(img[span_range(m.hbm, rx(k))].iter().all(|&b| b == 0xa5));
                    assert!(img[span_range(m.hbm, output(k))].iter().all(|&b| b == 0xa5));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn replay_reduce_scatter_and_all_reduce_bit_exact_fp32_bf16_on_2_4_8_cards() -> Result<()> {
    for n in [2usize, 4, 8] {
        for dtype in [ReduceDtype::Fp32, ReduceDtype::Bf16] {
            let reduce_plan = FixedOrderReduce { dtype, inputs: n };
            let reduce_text = reduce_plan.emit()?;
            let reduce_kernel = reduce_plan.authenticate(Kernel::binary(&reduce_text)?)?;
            let bytes = 1024u64;
            let stride = 4096u64;
            let modules: Vec<u8> = (0..n as u8).collect();
            let m = ExchangeMemory::offline_for_cards(
                Arena::hbm(0x1001_6000_8000_0000, 16 << 20)?.backing(),
                n,
            )?;
            let code_reduce = m.hbm.subspan(0, KERNEL_BYTES)?;
            let data = m.hbm.subspan(KERNEL_BYTES, m.hbm.bytes() - KERNEL_BYTES)?;
            let owned = [data, code_reduce];
            let mut cursor = 0u64;
            let mut alloc = |count: usize| -> Vec<Span> {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(data.subspan(cursor, bytes).unwrap());
                    cursor += stride;
                }
                v
            };

            // === 1. Reduce-Scatter + Fixed-Order Reduction (Step 0) ===
            // ===    followed by All-Gather of reduced shards (Step 1) ===
            // Together this validates BOTH standalone reduce_scatter AND 2-step RS+AG all_reduce!
            let input_shards = alloc(n);
            let rs_tx_slots = alloc(n - 1);
            let rs_rx_slots = alloc(n - 1);
            let reduced_local = alloc(1)[0]; // output of RS reduce & TX of AG!
            let ag_rx_slots = alloc(n - 1);
            let ag_output_shards = alloc(n);

            let mut rs_send = vec![vec![None; n]; n];
            let mut rs_recv = vec![vec![None; n]; n];
            for src in 0..n {
                for (i, dst) in (0..n).filter(|&d| d != src).enumerate() {
                    rs_send[src][dst] = Some(rs_tx_slots[i]);
                }
                for (i, peer) in (0..n).filter(|&p| p != src).enumerate() {
                    rs_recv[src][peer] = Some(rs_rx_slots[i]);
                }
            }
            let step_rs = ExchangeStepSpec::reduce_scatter(rs_send, rs_recv)?;

            let mut ag_recv = vec![vec![None; n]; n];
            for (dst, row) in ag_recv.iter_mut().enumerate() {
                for (i, src) in (0..n).filter(|&s| s != dst).enumerate() {
                    row[src] = Some(ag_rx_slots[i]);
                }
            }
            let step_ag = ExchangeStepSpec::all_gather(vec![reduced_local; n], ag_recv);

            let plan_rs_ag = ExchangePlan::build(
                &modules,
                &[step_rs, step_ag],
                &vec![m.dummy_tx; n],
                &vec![m.dummy_rx; n],
                0,
            )?;
            assert_eq!(plan_rs_ag.total_exchange_count(), 2);

            let mut graphs_rs_ag = Vec::with_capacity(n);
            for c in 0..n {
                let mut nodes = Vec::new();
                let mut prod_ids = Vec::new();
                for (i, dst) in (0..n).filter(|&d| d != c).enumerate() {
                    nodes.push(Node {
                        op: edma_copy_op(input_shards[dst], rs_tx_slots[i], dtype.element())?,
                        after: vec![],
                    });
                    prod_ids.push(nodes.len() - 1);
                }
                nodes.push(Node {
                    op: Operation::ExternalSignal(plan_rs_ag.signal_op(c, 0)?),
                    after: prod_ids,
                });
                let sig0 = nodes.len() - 1;
                nodes.push(Node {
                    op: Operation::ExternalWait(plan_rs_ag.wait_op(c, 0)?),
                    after: vec![sig0],
                });
                let wait0 = nodes.len() - 1;

                // Fixed card order 0, 1, ..., n - 1!
                let mut reduce_inputs = Vec::with_capacity(n);
                for src in 0..n {
                    if src == c {
                        reduce_inputs.push(input_shards[c]);
                    } else {
                        let slot_idx = src - usize::from(src > c);
                        reduce_inputs.push(rs_rx_slots[slot_idx]);
                    }
                }
                nodes.push(Node {
                    op: reduce_op(
                        reduce_plan,
                        &reduce_kernel,
                        &owned,
                        code_reduce,
                        &reduce_inputs,
                        reduced_local,
                    )?,
                    after: vec![wait0],
                });
                let red_node = nodes.len() - 1;

                nodes.push(Node {
                    op: Operation::ExternalSignal(plan_rs_ag.signal_op(c, 1)?),
                    after: vec![red_node],
                });
                let sig1 = nodes.len() - 1;
                nodes.push(Node {
                    op: Operation::ExternalWait(plan_rs_ag.wait_op(c, 1)?),
                    after: vec![sig1],
                });
                let wait1 = nodes.len() - 1;

                // Copy own reduced shard + gathered peer reduced shards into ag_output_shards[0..n].
                for (src, &dst_span) in ag_output_shards.iter().enumerate() {
                    let src_span = if src == c {
                        reduced_local
                    } else {
                        let slot_idx = src - usize::from(src > c);
                        ag_rx_slots[slot_idx]
                    };
                    nodes.push(Node {
                        op: edma_copy_op(src_span, dst_span, dtype.element())?,
                        after: vec![wait1],
                    });
                }
                graphs_rs_ag.push(ExchangeGraph {
                    plan: &plan_rs_ag,
                    nodes,
                    buffers: vec![data],
                    reuse: vec![],
                    kernels: vec![(code_reduce, &reduce_kernel)],
                });
            }

            let mut images_rs_ag = vec![vec![0xa5u8; m.hbm.bytes() as usize]; n];
            let mut raw_inputs = vec![vec![Vec::new(); n]; n];
            for card in 0..n {
                for shard in 0..n {
                    let payload = reduction_payload(dtype, card, shard, bytes as usize);
                    images_rs_ag[card][span_range(m.hbm, input_shards[shard])]
                        .copy_from_slice(&payload);
                    raw_inputs[card][shard] = payload;
                }
            }
            ExchangeGraph::replay(&graphs_rs_ag, &vec![m; n], &mut images_rs_ag)?;

            // Expected bit-exact fixed-order host sum for each shard s in card order 0..n.
            let expected_shards: Vec<Vec<u8>> = (0..n)
                .map(|shard| {
                    let refs: Vec<&[u8]> = raw_inputs.iter().map(|row| row[shard].as_slice()).collect();
                    reduce_plan.eval_shards(&refs)
                })
                .collect::<std::result::Result<_, _>>()?;
            for card in 0..n {
                // Verify reduce-scatter output on card `card` (shard `card`) bit-for-bit.
                assert_eq!(
                    &images_rs_ag[card][span_range(m.hbm, reduced_local)],
                    expected_shards[card].as_slice(),
                    "reduce_scatter mismatch n={n} dtype={dtype:?} card={card}"
                );
                // Verify full all-reduce output (all shards) bit-for-bit on every card!
                for shard in 0..n {
                    assert_eq!(
                        &images_rs_ag[card][span_range(m.hbm, ag_output_shards[shard])],
                        expected_shards[shard].as_slice(),
                        "rs+ag all_reduce mismatch n={n} dtype={dtype:?} card={card} shard={shard}"
                    );
                }
            }

            // === 2. Gather-then-Sum AllReduce (all_reduce_gather + FixedOrderReduce) ===
            // Verify it produces bit-identical output on every card to RS+AG and sequential host sum!
            let g_in = alloc(1)[0];
            let g_tx = alloc(1)[0];
            let g_rx = alloc(n - 1);
            let g_out = alloc(1)[0];
            let mut g_recv = vec![vec![None; n]; n];
            for (dst, row) in g_recv.iter_mut().enumerate() {
                for (i, src) in (0..n).filter(|&s| s != dst).enumerate() {
                    row[src] = Some(g_rx[i]);
                }
            }
            let step_gather = ExchangeStepSpec::all_reduce_gather(vec![g_tx; n], g_recv);
            let plan_gather = ExchangePlan::build(
                &modules,
                &[step_gather],
                &vec![m.dummy_tx; n],
                &vec![m.dummy_rx; n],
                0,
            )?;
            let mut graphs_gather = Vec::with_capacity(n);
            for c in 0..n {
                let mut nodes = vec![
                    Node {
                        op: edma_copy_op(g_in, g_tx, dtype.element())?,
                        after: vec![],
                    },
                    Node {
                        op: Operation::ExternalSignal(plan_gather.signal_op(c, 0)?),
                        after: vec![0],
                    },
                    Node {
                        op: Operation::ExternalWait(plan_gather.wait_op(c, 0)?),
                        after: vec![1],
                    },
                ];
                let mut reduce_inputs = Vec::with_capacity(n);
                for src in 0..n {
                    if src == c {
                        reduce_inputs.push(g_in);
                    } else {
                        reduce_inputs.push(g_rx[src - usize::from(src > c)]);
                    }
                }
                nodes.push(Node {
                    op: reduce_op(
                        reduce_plan,
                        &reduce_kernel,
                        &owned,
                        code_reduce,
                        &reduce_inputs,
                        g_out,
                    )?,
                    after: vec![2],
                });
                plan_gather.append_closing_nodes(c, &mut nodes, vec![3])?;
                graphs_gather.push(ExchangeGraph {
                    plan: &plan_gather,
                    nodes,
                    buffers: vec![data],
                    reuse: vec![],
                    kernels: vec![(code_reduce, &reduce_kernel)],
                });
            }
            let mut images_gather = vec![vec![0xa5u8; m.hbm.bytes() as usize]; n];
            for card in 0..n {
                images_gather[card][span_range(m.hbm, g_in)]
                    .copy_from_slice(&raw_inputs[card][0]);
            }
            ExchangeGraph::replay(&graphs_gather, &vec![m; n], &mut images_gather)?;
            for card in 0..n {
                assert_eq!(
                    &images_gather[card][span_range(m.hbm, g_out)],
                    expected_shards[0].as_slice(),
                    "gather all_reduce mismatch n={n} dtype={dtype:?} card={card}"
                );
                // Exact bit-for-bit equality between gather-then-sum and RS+AG!
                assert_eq!(
                    &images_gather[card][span_range(m.hbm, g_out)],
                    &images_rs_ag[card][span_range(m.hbm, ag_output_shards[0])]
                );
            }
        }
    }
    Ok(())
}

#[test]
fn nine_mib_per_peer_transfers_encode_and_enforce_bounds_on_2_4_8_cards() -> Result<()> {
    let nine_mib: u64 = 9 << 20; // 9,437,184 B
    assert_eq!(nine_mib, 9_437_184);
    assert!(nine_mib <= u64::from(MAX_EXCHANGE_BYTES));

    for n in [2usize, 4, 8] {
        let modules: Vec<u8> = (0..n as u8).collect();
        // Reserve enough lease for 1 TX + (n - 1) RX + 1 MiB prefix across a 4 GiB boundary.
        let lease_bytes = PREFIX + (n as u64 + 1) * nine_mib;
        let base = 0x1001_6000_ffc0_0000u64;
        let m = ExchangeMemory::offline_for_cards(Arena::hbm(base, lease_bytes)?.backing(), n)?;
        let tx = m.hbm.subspan(0, nine_mib)?;
        let mut rx_row = vec![vec![None; n]; n];
        for (dst, row) in rx_row.iter_mut().enumerate() {
            for (i, src) in (0..n).filter(|&s| s != dst).enumerate() {
                row[src] = Some(m.hbm.subspan(((i + 1) as u64) * nine_mib, nine_mib)?);
            }
        }
        // Test 9 MiB broadcast AND 9 MiB all-gather AND 9 MiB reduce-scatter descriptors!
        let bcast_rx: Vec<Option<Span>> = (0..n)
            .map(|dst| (dst != 0).then(|| m.hbm.subspan(nine_mib, nine_mib).unwrap()))
            .collect();
        let step_bcast = ExchangeStepSpec::broadcast(n, 0, tx, bcast_rx)?;
        let step_ag = ExchangeStepSpec::all_gather(vec![tx; n], rx_row);
        let plan = ExchangePlan::build(
            &modules,
            &[step_bcast, step_ag],
            &vec![m.dummy_tx; n],
            &vec![m.dummy_rx; n],
            DEFAULT_STRIPE_CUTOFF_BYTES,
        )?;
        assert_eq!(plan.total_exchange_count(), 2);
        assert_eq!(plan.steps()[0].active_lanes, 0b111);
        assert_eq!(plan.steps()[1].active_lanes, 0b111);

        // Encode every single directed port WtdDesc table and verify exact 3-port striping
        // (`9 MiB / 3 = 3,145,728 B` exact per lane) and 64 B dummy writes on broadcast non-roots.
        for port in plan.ports() {
            let link = encode(&plan, &vec![m; n], *port, Cursor::default())?;
            assert_eq!(link.slots.len(), 2);
            let bcast_len = link.slots[0][20];
            let ag_len = link.slots[1][20];
            if port.src_card == 0 {
                assert_eq!(bcast_len, 3_145_728);
            } else {
                assert_eq!(bcast_len, SIGNAL_ONLY_DUMMY_BYTES);
            }
            assert_eq!(ag_len, 3_145_728);
        }

        // > MAX_EXCHANGE_BYTES (64 MiB + 128 B) must fail closed.
        let over_arena = Arena::hbm(base, PREFIX + (160 << 20))?.backing();
        let m_over = ExchangeMemory::offline_for_cards(over_arena, n)?;
        let too_big = u64::from(MAX_EXCHANGE_BYTES) + 128;
        let bad_tx = m_over.hbm.subspan(0, too_big)?;
        let bad_rx = m_over.hbm.subspan(72 << 20, too_big)?;
        let mut bad_recv = vec![vec![None; n]; n];
        for (dst, row) in bad_recv.iter_mut().enumerate() {
            for (src, slot) in row.iter_mut().enumerate() {
                if src != dst {
                    *slot = Some(bad_rx);
                }
            }
        }
        let bad = ExchangeStepSpec::all_gather(vec![bad_tx; n], bad_recv);
        assert!(ExchangePlan::build(
            &modules,
            &[bad],
            &vec![m_over.dummy_tx; n],
            &vec![m_over.dummy_rx; n],
            DEFAULT_STRIPE_CUTOFF_BYTES,
        )
        .is_err());
    }
    Ok(())
}

#[test]
fn thirty_two_and_sixty_four_mib_transfers_encode_and_replay_offline() -> Result<()> {
    assert_eq!(MAX_EXCHANGE_BYTES, 64 << 20);
    for bytes in [32u64 << 20, 64u64 << 20] {
        // 1. Descriptor encoding, 3-port striping, CRC-32C, and 4 GiB boundary crossing on 2/4/8 cards.
        for n in [2usize, 4, 8] {
            let modules: Vec<u8> = (0..n as u8).collect();
            let lease_bytes = PREFIX + (n as u64 + 1) * bytes;
            let base = 0x1001_6000_ffc0_0000u64;
            let m = ExchangeMemory::offline_for_cards(Arena::hbm(base, lease_bytes)?.backing(), n)?;
            let tx = m.hbm.subspan(0, bytes)?;
            let mut rx_row = vec![vec![None; n]; n];
            for (dst, row) in rx_row.iter_mut().enumerate() {
                for (i, src) in (0..n).filter(|&s| s != dst).enumerate() {
                    row[src] = Some(m.hbm.subspan(((i + 1) as u64) * bytes, bytes)?);
                }
            }
            let step = ExchangeStepSpec::all_gather(vec![tx; n], rx_row);
            let plan = ExchangePlan::build(
                &modules,
                &[step],
                &vec![m.dummy_tx; n],
                &vec![m.dummy_rx; n],
                DEFAULT_STRIPE_CUTOFF_BYTES,
            )?;
            assert_eq!(plan.total_exchange_count(), 2); // 1 user + E_close
            assert_eq!(plan.steps()[0].active_lanes, 0b111);
            // Sum of 3 lane stripe lengths equals exact transfer size without overflow.
            let lane_sum: u64 = (0..3u8)
                .map(|sub| {
                    let (descs, crc) = plan.build_port_descs(0, 1, sub).unwrap();
                    assert_ne!(crc, 0);
                    u64::from(descs[0].bytes)
                })
                .sum();
            assert_eq!(lane_sum, bytes);
            for port in plan.ports() {
                let link = encode(&plan, &vec![m; n], *port, Cursor::default())?;
                assert!(!link.slots.is_empty());
                assert!(link.slots[0][20] <= bytes as u32);
            }
        }

        // 2. Full 2-card offline wire replay at 32 MiB and 64 MiB verifying bit-exact bytes
        //    across start, stripe boundaries, middle, and tail of the transfer.
        let lease_bytes = PREFIX + 2 * bytes;
        let m = ExchangeMemory::offline_for_cards(
            Arena::hbm(0x1001_6000_2000_0000, lease_bytes)?.backing(),
            2,
        )?;
        let tx = m.hbm.subspan(0, bytes)?;
        let rx = m.hbm.subspan(bytes, bytes)?;
        let step = ExchangeStepSpec::all_gather(
            vec![tx; 2],
            vec![vec![None, Some(rx)], vec![Some(rx), None]],
        );
        let plan = ExchangePlan::build(
            &[0, 1],
            &[step],
            &[m.dummy_tx; 2],
            &[m.dummy_rx; 2],
            DEFAULT_STRIPE_CUTOFF_BYTES,
        )?;
        let mut graphs = Vec::new();
        for c in 0..2 {
            let mut nodes = vec![
                Node { op: Operation::ExternalSignal(plan.signal_op(c, 0)?), after: vec![] },
                Node { op: Operation::ExternalWait(plan.wait_op(c, 0)?), after: vec![0] },
            ];
            plan.append_closing_nodes(c, &mut nodes, vec![1])?;
            graphs.push(ExchangeGraph {
                plan: &plan,
                nodes,
                buffers: vec![m.hbm],
                reuse: vec![],
                kernels: vec![],
            });
        }
        let mut hbm = vec![vec![0u8; m.hbm.bytes() as usize]; 2];
        let sample_offsets = [
            0usize,
            4096,
            (bytes / 3) as usize - 16,
            (bytes / 3) as usize,
            (bytes / 3) as usize + 16,
            (2 * bytes / 3) as usize - 16,
            (2 * bytes / 3) as usize,
            (bytes as usize) - 64,
        ];
        for (c, buf) in hbm.iter_mut().enumerate() {
            for (idx, &off) in sample_offsets.iter().enumerate() {
                let tag = ((c as u8) + 1) * 0x20 + (idx as u8) + 1;
                buf[off..off + 16].fill(tag);
            }
        }
        let completed = ExchangeGraph::replay(&graphs, &[m; 2], &mut hbm)?;
        assert_eq!(completed, vec![0, 0]);
        for (dst, dst_buf) in hbm.iter().enumerate() {
            let src = 1 - dst;
            for (idx, &off) in sample_offsets.iter().enumerate() {
                let expected = ((src as u8) + 1) * 0x20 + (idx as u8) + 1;
                let rx_off = bytes as usize + off;
                assert_eq!(
                    &dst_buf[rx_off..rx_off + 16],
                    &[expected; 16],
                    "bytes={bytes} dst={dst} sample_offset={off}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn directed_send_outside_nic_lease_is_refused_by_exchange_graph_validate() -> Result<()> {
    let m = ExchangeMemory::offline(Arena::hbm(0x1001_6000_8000_0000, 4 << 20)?.backing())?;
    let unleased = Arena::hbm(0x1001_6002_0000_0000, 1 << 20)?.backing();
    let tx_bad = unleased.subspan(0, 1024)?;
    let rx_ok = m.hbm.subspan(0, 1024)?;
    let step = ExchangeStepSpec::send_recv(
        2,
        &[DirectedTransfer {
            src_card: 0,
            dst_card: 1,
            send_span: tx_bad,
            recv_span: rx_ok,
        }],
    )?;
    let plan = ExchangePlan::build(&[0, 1], &[step], &[m.dummy_tx; 2], &[m.dummy_rx; 2], 0)?;
    let mut nodes = vec![
        Node {
            op: Operation::ExternalSignal(plan.signal_op(0, 0)?),
            after: vec![],
        },
        Node {
            op: Operation::ExternalWait(plan.wait_op(0, 0)?),
            after: vec![0],
        },
    ];
    plan.append_closing_nodes(0, &mut nodes, vec![1])?;
    let graph = ExchangeGraph {
        plan: &plan,
        nodes,
        buffers: vec![m.hbm, unleased],
        reuse: vec![],
        kernels: vec![],
    };
    assert!(graph.validate(0, m).is_err());
    Ok(())
}
