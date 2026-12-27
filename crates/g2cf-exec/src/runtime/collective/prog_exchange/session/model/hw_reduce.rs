// SPDX-License-Identifier: MIT OR Apache-2.0
//! Decode the posted WQE and update each stripe before publishing its SOB.
//! Use the fixed-order arithmetic contract as the model. NIC handling of
//! exceptional values still needs a live comparison with that contract.
use super::*;
use crate::tpc::native::reduce::{bf16_add_tpc, fp32_add_tpc};
use g2cf_proto::network::wtd::{RED_BF16_ADD, RED_FP32_ADD};

pub(super) fn deliver(op: u32, src: &[u8], dst: &mut [u8]) -> Result<()> {
    if src.len() != dst.len() || src.is_empty() {
        return Err("invalid NIC payload size".into());
    }
    match op {
        0 => dst.copy_from_slice(src),
        RED_FP32_ADD if src.len().is_multiple_of(4) => {
            for (a, b) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                let sum = fp32_add_tpc(
                    u32::from_le_bytes((*a).try_into()?),
                    u32::from_le_bytes(b.try_into()?),
                );
                a.copy_from_slice(&sum.to_le_bytes());
            }
        }
        RED_BF16_ADD if src.len().is_multiple_of(2) => {
            for (a, b) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
                let sum = bf16_add_tpc(
                    u16::from_le_bytes((*a).try_into()?),
                    u16::from_le_bytes(b.try_into()?),
                );
                a.copy_from_slice(&sum.to_le_bytes());
            }
        }
        _ => return Err("invalid NIC reduction opcode or stripe".into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        packets::dag::{DEFAULT_STRIPE_CUTOFF_BYTES, EdmaTransfer, ExchangeStepSpec, HwReduction},
        tpc::native::reduce::{FixedOrderReduce, ReduceDtype},
    };

    fn memory() -> Result<ExchangeMemory> {
        ExchangeMemory::offline_for_cards(Arena::hbm(0x1001_6001_8000_0000, 2 << 20)?.backing(), 8)
    }

    fn plan(m: ExchangeMemory, specs: &[ExchangeStepSpec]) -> Result<ExchangePlan> {
        Ok(ExchangePlan::build(
            &[0, 1],
            specs,
            &[m.dummy_tx; 2],
            &[m.dummy_rx; 2],
            DEFAULT_STRIPE_CUTOFF_BYTES,
        )?)
    }

    fn graph(
        plan: &ExchangePlan,
        card: usize,
        m: ExchangeMemory,
        dtype: ReduceDtype,
    ) -> Result<ExchangeGraph<'_>> {
        let tx = plan.steps()[1].send_spans[card].unwrap();
        let rx = plan.steps()[1].recv_spans[card][1 - card].unwrap();
        let copy = |a, b| {
            EdmaTransfer::linear(a, b, tx.bytes() as u32, dtype.element()).map(Operation::Edma)
        };
        let mut nodes = vec![Node {
            op: copy(tx, rx)?,
            after: vec![],
        }];
        for k in 0..2 {
            nodes.push(Node {
                op: Operation::ExternalSignal(plan.signal_op(card, k)?),
                after: vec![nodes.len() - 1],
            });
            nodes.push(Node {
                op: Operation::ExternalWait(plan.wait_op(card, k)?),
                after: vec![nodes.len() - 1],
            });
        }
        nodes.push(Node {
            op: copy(rx, m.hbm.subspan(2 * tx.bytes(), tx.bytes())?)?,
            after: vec![4],
        });
        Ok(ExchangeGraph {
            plan,
            nodes,
            buffers: vec![m.hbm],
            reuse: vec![rx],
            kernels: vec![],
        })
    }

    #[test]
    fn hw_add_replay_matches_fixed_order_and_gates_readers() -> Result<()> {
        let m = memory()?;
        for (op, dtype) in [
            (HwReduction::Fp32Add, ReduceDtype::Fp32),
            (HwReduction::Bf16Add, ReduceDtype::Bf16),
        ] {
            for bytes in [2048, 8192, 36864] {
                let tx = m.hbm.subspan(0, bytes)?;
                let rx = m.hbm.subspan(bytes, bytes)?;
                let specs = ExchangeStepSpec::all_reduce_hw_add_2card([tx; 2], [rx; 2], op);
                let p = plan(m, &specs)?;
                let lanes = if bytes > 8192 { 3 } else { 1 };
                for card in 0..2 {
                    let mut stripes = 0;
                    for lane in 0..3 {
                        for d in p.build_port_descs(card, 1 - card, lane)?.0 {
                            if d.exchange_idx == 0 {
                                assert_eq!((d.bytes, d.reduction), (64, 0));
                            } else {
                                stripes += 1;
                                assert_eq!(
                                    (d.bytes, d.reduction),
                                    (bytes as u32 / lanes, op as u32)
                                );
                            }
                        }
                    }
                    assert_eq!(stripes, lanes);
                }
                let graphs = [graph(&p, 0, m, dtype)?, graph(&p, 1, m, dtype)?];
                let n = bytes as usize;
                let inputs = [0, 1].map(|c| collectives::reduction_payload(dtype, c, 0, n));
                let want =
                    FixedOrderReduce { dtype, inputs: 2 }.eval_shards(&[&inputs[0], &inputs[1]])?;
                for tiled in [false, true] {
                    let mut data = vec![vec![0xa5; m.hbm.bytes() as usize]; 2];
                    for c in 0..2 {
                        data[c][..n].copy_from_slice(&inputs[c]);
                    }
                    if tiled {
                        ExchangeGraph::replay_tiled(&graphs, &[m; 2], &mut data)?;
                    } else {
                        ExchangeGraph::replay(&graphs, &[m; 2], &mut data)?;
                    }
                    for c in 0..2 {
                        assert_eq!(data[c][..n], inputs[c]);
                        assert_eq!(data[c][n..2 * n], want);
                        assert_eq!(data[c][2 * n..3 * n], want);
                        assert_eq!(data[c][3 * n], 0xa5);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn hw_add_waits_for_the_slowest_seed_and_protects_tail_readers() -> Result<()> {
        let m = memory()?;
        let tx = m.hbm.subspan(0, 2048)?;
        let rx = m.hbm.subspan(2048, 2048)?;
        let p = plan(
            m,
            &ExchangeStepSpec::all_reduce_hw_add_2card([tx; 2], [rx; 2], HwReduction::Fp32Add),
        )?;
        let g = graph(&p, 0, m, ReduceDtype::Fp32)?;
        let dag = g.compile(0, m, commands(2)?)?;
        let mut card = Card::decode(&dag, &g, [0; 48])?;
        let mut image = vec![0xa5; m.hbm.bytes() as usize];
        image[..2048].fill(7);
        let last = std::mem::take(&mut card.queues[7]);
        card.progress(&g, m, &mut image, &mut [])?;
        assert_eq!(card.sob[792..801], [0; 9]); // one eDMA rank still outstanding
        card.queues[7] = last;
        card.progress(&g, m, &mut image, &mut [])?;
        assert_eq!(image[2048..4096], [7; 2048]);
        assert_eq!(card.sob[792..801], [1, 0, 0, 0, 0, 0, 0, 0, 0]); // only ready on lane 0
        card.write(801, SOB_ADD_ONE)?;
        card.progress(&g, m, &mut image, &mut [])?;
        assert_eq!(card.sob[795], 1); // ADD on lane 1 after peer readiness
        assert_eq!(image[4096..6144], [0xa5; 2048]); // reader still gated
        let boundary = ProgramBoundarySpans::from_dag_nodes(&g.nodes, &g.buffers, false)?;
        assert!(boundary.first_wait_rx_spans.is_empty());
        validate_cross_step_receive_reuse(std::slice::from_ref(&boundary))?;
        let next = ProgramBoundarySpans {
            has_exchanges: true,
            first_wait_rx_spans: vec![rx],
            tail_or_zero_step_spans: vec![],
            inter_step_barrier: false,
        };
        assert!(matches!(
            validate_cross_step_receive_reuse(&[boundary, next]),
            Err(ExchangeError::CrossStepReceiveReuse {
                prev_program: 0,
                next_program: 1
            })
        ));
        Ok(())
    }

    #[test]
    fn hw_add_requires_seed_before_readiness_and_readers_after_wait() -> Result<()> {
        let m = memory()?;
        let tx = m.hbm.subspan(0, 2048)?;
        let rx = m.hbm.subspan(2048, 2048)?;
        let p = plan(
            m,
            &ExchangeStepSpec::all_reduce_hw_add_2card([tx; 2], [rx; 2], HwReduction::Fp32Add),
        )?;
        let make = || graph(&p, 0, m, ReduceDtype::Fp32);
        let cmd = commands(2)?;
        let mut g = make()?;
        g.nodes[1].after.clear();
        assert!(p.validate_dag(0, &g.nodes).is_err());
        g.nodes[0].after = vec![3]; // seed after the ADD signal
        assert!(g.compile(0, m, cmd).is_err());
        g.nodes.remove(0);
        for node in &mut g.nodes {
            for edge in &mut node.after {
                *edge -= 1;
            }
        }
        assert!(p.validate_dag(0, &g.nodes).is_err());
        let mut g = make()?;
        g.nodes[3].after = vec![1]; // local readiness alone is insufficient
        assert!(p.validate_dag(0, &g.nodes).is_err());
        let mut g = make()?;
        g.nodes[5].after = vec![3]; // read before arrival
        assert!(g.compile(0, m, cmd).is_err());
        let mut g = make()?;
        g.reuse.clear();
        assert!(g.compile(0, m, cmd).is_err());
        g.reuse = vec![rx, tx];
        assert!(g.compile(0, m, cmd).is_err());
        let mut g = make()?;
        g.nodes[1].op = Operation::ExternalSignal(p.signal_op(0, 0)?.with_timestamp(rx));
        assert!(g.compile(0, m, cmd).is_err());
        assert!(
            graph(&p, 0, m, ReduceDtype::Bf16)?
                .compile(0, m, cmd)
                .is_err()
        );
        assert!(p.with_two_in_flight().is_err());
        Ok(())
    }

    #[test]
    fn hw_add_rejects_other_counts_opcodes_shapes_stripes_and_aliases() -> Result<()> {
        let m = memory()?;
        let tx = m.hbm.subspan(0, 2048)?;
        let rx = m.hbm.subspan(2048, 2048)?;
        let pair =
            ExchangeStepSpec::all_reduce_hw_add_2card([tx; 2], [rx; 2], HwReduction::Fp32Add);
        for n in 3..=8 {
            let modules: Vec<_> = (0..n as u8).collect();
            assert_eq!(
                ExchangePlan::build(
                    &modules,
                    &pair,
                    &vec![m.dummy_tx; n],
                    &vec![m.dummy_rx; n],
                    8192
                )
                .unwrap_err(),
                ExchangeError::ReductionCardCount { cards: n }
            );
        }
        assert!(plan(m, &pair[1..]).is_err());
        for red in [1, 0x2f, 0x20f, u32::MAX] {
            let mut bad = pair.clone();
            bad[1].reduction = red;
            assert!(plan(m, &bad).is_err());
            assert!(deliver(red, &[0; 4], &mut [0; 4]).is_err());
        }
        let mut sparse = pair.clone();
        sparse[1].send_spans[1] = None;
        sparse[1].recv_spans[0][1] = None;
        assert!(plan(m, &sparse).is_err());
        for op in [HwReduction::Fp32Add, HwReduction::Bf16Add] {
            for bad in [tx, m.hbm.subspan(128, 2048)?, m.sram.subspan(0, 2048)?] {
                assert!(
                    plan(
                        m,
                        &ExchangeStepSpec::all_reduce_hw_add_2card([tx; 2], [rx, bad], op)
                    )
                    .is_err()
                );
                assert!(
                    plan(
                        m,
                        &ExchangeStepSpec::all_reduce_hw_add_2card([tx, bad], [rx, tx], op)
                    )
                    .is_err()
                );
            }
            for bytes in [2048, 35840, 262_144] {
                let mut bad = ExchangeStepSpec::all_reduce_hw_add_2card(
                    [m.hbm.subspan(0, bytes)?; 2],
                    [m.hbm.subspan(bytes, bytes)?; 2],
                    op,
                );
                bad[1].active_lanes = Some(7);
                assert_eq!(
                    plan(m, &bad).unwrap_err().downcast_ref::<ExchangeError>(),
                    Some(&ExchangeError::BadReductionStripe)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn hw_add_digest_distinguishes_each_opcode_and_preserves_plain_closing_writes() -> Result<()> {
        let m = memory()?;
        let tx = m.hbm.subspan(0, 2048)?;
        let rx = m.hbm.subspan(2048, 2048)?;
        let mut specs =
            ExchangeStepSpec::all_reduce_hw_add_2card([tx; 2], [rx; 2], HwReduction::Fp32Add)
                .to_vec();
        specs.push(specs[0].clone());
        let mut digests = std::collections::BTreeSet::new();
        for op in [0, RED_FP32_ADD, RED_BF16_ADD] {
            specs[1].reduction = op;
            let p = plan(m, &specs)?;
            assert!(digests.insert(p.schedule_digest()));
            assert!(p.has_closing_exchange());
            for lane in 0..3 {
                for d in p.build_port_descs(0, 1, lane)?.0 {
                    assert_eq!(d.reduction, if d.exchange_idx == 1 { op } else { 0 });
                }
            }
        }
        Ok(())
    }
}
