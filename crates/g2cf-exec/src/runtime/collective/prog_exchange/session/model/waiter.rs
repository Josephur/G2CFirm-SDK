// SPDX-License-Identifier: MIT OR Apache-2.0
//! Hold both actual MME descriptors at commit. Only the eDMA arrival
//! queue can consume the last stripe and release a reader at this point.
use super::*;
use crate::{
    packets::dag::{EdmaTransfer, ExchangeStepSpec, ExchangeWaiter},
    tpc::Element,
};
use g2cf_mme_desc::{Bf16Matrix, Gemm};

const EDMA: ExchangeWaiter = ExchangeWaiter::ComputeEdma(0);

fn memory() -> Result<ExchangeMemory> {
    ExchangeMemory::offline(Arena::hbm(0x1001_6000_8000_0000, 2 << 20)?.backing())
}

fn plan(m: ExchangeMemory, queue: ExchangeWaiter) -> Result<ExchangePlan> {
    let tx = m.hbm.subspan(0, 8192)?;
    let rx = m.hbm.subspan(8192, 8192)?;
    let spec = ExchangeStepSpec::all_gather(
        vec![tx; 2],
        vec![vec![None, Some(rx)], vec![Some(rx), None]],
    )
    .with_active_lanes(7)
    .with_waiter(queue);
    Ok(ExchangePlan::build(
        &[0, 1],
        &[spec],
        &[m.dummy_tx; 2],
        &[m.dummy_rx; 2],
        0,
    )?)
}

fn graph(m: ExchangeMemory, plan: &ExchangePlan, c: usize) -> Result<ExchangeGraph<'_>> {
    let block = |i: u64| m.hbm.subspan(i * 8192, 8192).unwrap();
    let mat = |i| Bf16Matrix::new(block(i).address(), 8192, 64);
    let load = Gemm::bf16(64, 64, 64, mat(0), mat(2), mat(3)).unwrap();
    let mut nodes = vec![
        Node {
            op: Operation::ExternalSignal(plan.signal_op(c, 0)?),
            after: vec![],
        },
        Node {
            op: Operation::Gemm(load),
            after: vec![0],
        },
        Node {
            op: Operation::ExternalWait(plan.wait_op(c, 0)?.with_timestamp(block(5))),
            after: vec![0],
        },
        Node {
            op: Operation::Edma(EdmaTransfer::linear(
                block(1),
                block(4),
                8192,
                Element::Bf16,
            )?),
            after: vec![2],
        },
    ];
    plan.append_closing_nodes(c, &mut nodes, vec![1, 3])?;
    Ok(ExchangeGraph {
        plan,
        nodes,
        buffers: vec![m.hbm],
        reuse: vec![],
        kernels: vec![],
    })
}

#[test]
fn reader_finishes_before_held_product_only_with_edma_waiter() -> Result<()> {
    let m = memory()?;
    for queue in [ExchangeWaiter::Mme0, EDMA] {
        let plan = plan(m, queue)?;
        let graphs = [graph(m, &plan, 0)?, graph(m, &plan, 1)?];
        let g = &graphs[0];
        for tiled in [false, true] {
            let d = g.compile_in(0, m, commands(2)?, m.hbm, m.hbm, tiled)?;
            let mut initial = vec![vec![0xa5; m.hbm.bytes() as usize]; 2];
            for (c, b) in initial.iter_mut().enumerate() {
                b[..8192].fill(0x3e + c as u8);
                b[16384..24576].fill(0);
                for i in 0..64 {
                    b[16384 + i * 130..][..2].copy_from_slice(&0x3f80u16.to_le_bytes());
                }
            }
            let mut image = initial[0].clone();
            let mut card = Card::decode(&d, g, [0; 48])?;
            card.stalled = Some(1);
            card.progress(g, m, &mut image, &mut [])?;
            assert!(card.sob[792..801].contains(&1));
            assert!(
                card.queues[..2]
                    .iter()
                    .all(|q| matches!(q.front(),Some(Action::Work(w)) if w.node==1))
            );
            if queue == EDMA {
                assert_eq!(d.dispatch_nodes(1), Some(&[1, 2][..]));
                assert_eq!(d.edma_counters(), [10, 1]);
                assert_eq!(Dag::exchange_fence(Group::Edma, 0), 0x1000_007f_fc1c_a2dc);
                assert!(matches!(card.queues[3].front(), Some(Action::Wait(801, 3))));
                let mut list = d.exchange_lists(1)?.pop().unwrap();
                list.programs[0][0][2] += 4;
                assert!(Card::default().edma(&d, g, 1, list).is_err());
            }
            image[8192..16384].copy_from_slice(&initial[1][..8192]);
            for _ in 0..3 {
                assert!(card.stamps.is_empty());
                assert_eq!(image[32768..40960], [0xa5; 8192]);
                card.write(801, SOB_ADD_ONE)?;
                card.progress(g, m, &mut image, &mut [])?;
            }
            assert_eq!(image[24576..32768], [0xa5; 8192]);
            assert!(
                card.queues[..2]
                    .iter()
                    .all(|q| matches!(q.front(),Some(Action::Work(w)) if w.node==1))
            );
            if queue == EDMA {
                assert_eq!(card.stamps, [m.hbm.address() + 5 * 8192]);
                assert_eq!(&image[32768..40960], &initial[1][..8192]);
                assert_eq!(card.sob[801], 0);
                assert_eq!(card.sob[514..516], [10, 1]);
            } else {
                assert!(card.stamps.is_empty());
                assert_eq!(card.sob[801], 3);
                assert_eq!(image[32768..40960], [0xa5; 8192]);
            }
            card.stalled = None;
            card.progress(g, m, &mut image, &mut [])?;
            card.write(802, SOB_ADD_ONE)?;
            card.progress(g, m, &mut image, &mut [])?;
            assert!(card.queues.iter().all(VecDeque::is_empty));
            assert_eq!(card.fences, [0; 26]);
            assert_eq!(card.sob[512..516], d.exchange_counters().map(|v| v as u16));
            assert_eq!(&image[24576..32768], &initial[0][..8192]);
            assert_eq!(&image[32768..40960], &initial[1][..8192]);
            History::default().drain(&mut card)?;
            assert!(card.sob.iter().all(|&v| v == 0));
            // Also run the actual registered wire tables and both ACK paths.
            if tiled {
                ExchangeGraph::replay_tiled(&graphs, &[m; 2], &mut initial)?;
            } else {
                ExchangeGraph::replay(&graphs, &[m; 2], &mut initial)?;
            }
            for c in 0..2 {
                assert_eq!(&initial[c][32768..40960], &initial[1 - c][..8192]);
                assert_eq!(&initial[c][24576..32768], &initial[c][..8192]);
            }
        }
    }
    Ok(())
}

#[test]
fn rejects_unrouted_queues_and_mixed_card_digests_before_execution() -> Result<()> {
    let m = memory()?;
    for q in [
        ExchangeWaiter::Tpc(0),
        ExchangeWaiter::Tpc(255),
        ExchangeWaiter::ComputeEdma(1),
        ExchangeWaiter::ComputeEdma(255),
    ] {
        let err = plan(m, q).err().unwrap();
        assert_eq!(
            err.downcast_ref::<ExchangeError>(),
            Some(&ExchangeError::UnsupportedWaiter(q))
        );
    }
    let a = plan(m, ExchangeWaiter::Mme0)?;
    let b = plan(m, EDMA)?;
    assert_ne!(a.schedule_digest(), b.schedule_digest());
    assert_eq!(NIC_REGISTER_WAITER, 0);
    let mut images = vec![vec![0xa5; m.hbm.bytes() as usize]; 2];
    let err = ExchangeGraph::replay(&[graph(m, &a, 0)?, graph(m, &b, 1)?], &[m; 2], &mut images)
        .unwrap_err();
    assert!(matches!(
        err.downcast_ref::<ExchangeError>(),
        Some(ExchangeError::ScheduleDigestMismatch { .. })
    ));
    assert!(images.iter().flatten().all(|&v| v == 0xa5));
    Ok(())
}

#[test]
fn surplus_arrival_is_preserved_and_refused_at_drain() -> Result<()> {
    let m = memory()?;
    let plan = plan(m, EDMA)?;
    let g = graph(m, &plan, 0)?;
    let mut card = Card::decode(&g.compile(0, m, commands(2)?)?, &g, [0; 48])?;
    card.stalled = Some(1);
    let mut image = vec![0; m.hbm.bytes() as usize];
    for _ in 0..4 {
        card.write(801, SOB_ADD_ONE)?;
    }
    card.progress(&g, m, &mut image, &mut [])?;
    assert_eq!(card.sob[801], 1);
    assert!(History::default().drain(&mut card).is_err());
    Ok(())
}
