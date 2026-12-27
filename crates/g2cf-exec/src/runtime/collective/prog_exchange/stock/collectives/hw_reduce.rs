// SPDX-License-Identifier: MIT OR Apache-2.0
//! Two-card qualification. The lease holds just the send data and in-place result.
use super::*;
use crate::packets::dag::HwReduction;

pub(super) fn steps(
    bufs: &[CaseBuffers],
    k: usize,
    bytes: u64,
    dtype: ReduceDtype,
) -> Result<[ExchangeStepSpec; 2]> {
    let [a, b] = bufs else {
        return Err("hardware ADD requires exactly two cards".into());
    };
    Ok(ExchangeStepSpec::all_reduce_hw_add_2card(
        [at(a.tx, k, bytes)?, at(b.tx, k, bytes)?],
        [at(a.rx, k, bytes)?, at(b.rx, k, bytes)?],
        match dtype {
            ReduceDtype::Fp32 => HwReduction::Fp32Add,
            ReduceDtype::Bf16 => HwReduction::Bf16Add,
        },
    ))
}

pub(super) fn graph<'a>(
    plan: &'a ExchangePlan,
    card: usize,
    b: &CaseBuffers,
    dtype: ReduceDtype,
    bytes: u64,
) -> Result<ExchangeGraph<'a>> {
    let mut nodes = Vec::new();
    let mut reuse = Vec::new();
    let mut after = Vec::new();
    for k in 0..plan.user_exchange_count() / 2 {
        let output = at(b.rx, k, bytes)?;
        reuse.push(output);
        nodes.push(Node {
            op: edma_copy_op(at(b.tx, k, bytes)?, output, dtype.element())?,
            after,
        });
        for id in [2 * k, 2 * k + 1] {
            nodes.push(Node {
                op: Operation::ExternalSignal(plan.signal_op(card, id)?.with_timestamp(at(
                    b.ticks,
                    2 * id,
                    128,
                )?)),
                after: vec![nodes.len() - 1],
            });
            nodes.push(Node {
                op: Operation::ExternalWait(plan.wait_op(card, id)?.with_timestamp(at(
                    b.ticks,
                    2 * id + 1,
                    128,
                )?)),
                after: vec![nodes.len() - 1],
            });
        }
        after = vec![nodes.len() - 1];
    }
    Ok(ExchangeGraph {
        plan,
        nodes,
        buffers: vec![b.tx, b.rx, b.ticks],
        reuse,
        kernels: vec![],
    })
}

/// Run the exact dry-run graphs, including every ready/ADD pair. The model
/// ignores timestamps and needs only the two wire images.
pub(super) fn replay(
    graphs: &[ExchangeGraph<'_>],
    dags: &[crate::packets::dag::Dag],
    memory: &[ExchangeMemory],
    bufs: &[CaseBuffers],
    dtype: ReduceDtype,
    bytes: usize,
) -> Result<()> {
    let steps = graphs[0].plan.user_exchange_count() / 2;
    let mut images = vec![vec![0xa5; memory[0].hbm.bytes() as usize]; 2];
    let range = |card: usize, span: Span, k: usize| {
        let start = (span.address() - memory[card].hbm.address()) as usize + k * bytes;
        start..start + bytes
    };
    for (c, image) in images.iter_mut().enumerate() {
        for k in 0..steps {
            image[range(c, bufs[c].tx, k)]
                .copy_from_slice(&reduction_input_bytes(dtype, c, k, 0, bytes));
        }
    }
    ExchangeGraph::replay_bound(graphs, memory, &mut images, dags, &mut [vec![], vec![]])?;
    for k in 0..steps {
        let inputs = [0, 1].map(|c| reduction_input_bytes(dtype, c, k, 0, bytes));
        let expected =
            FixedOrderReduce { dtype, inputs: 2 }.eval_shards(&[&inputs[0], &inputs[1]])?;
        for (c, image) in images.iter().enumerate() {
            if image[range(c, bufs[c].tx, k)] != inputs[c]
                || image[range(c, bufs[c].rx, k)] != expected
            {
                return Err(format!("NIC ADD replay mismatch card={c} step={k}").into());
            }
        }
    }
    println!(
        "DRY_RUN replay=hw-reduce-{} bytes={bytes} steps={steps} cards=2 mismatches=0",
        dtype.as_str()
    );
    Ok(())
}

#[test]
fn hw_add_cli_patterns_require_two_cards_and_replay_both_widths() -> Result<()> {
    assert!(
        !CollectivePattern::All
            .cases()
            .iter()
            .any(|c| matches!(c, CollectiveCase::HwAdd(_)))
    );
    for name in ["hw-reduce-fp32", "hw-reduce-bf16"] {
        let pattern = CollectivePattern::parse(name)?;
        let mut cfg = ProgExchangeConfig {
            mode: ExchangeMode::AllToAll,
            modules: vec![0, 1],
            sizes: vec![8192, 36_864],
            steps: 3,
            dry_run: true,
            ..Default::default()
        };
        assert_eq!(run_collectives(cfg.clone(), pattern)?, EXIT_PASS);
        for count in [1, 3, 4, 8] {
            cfg.modules = (0..count).collect();
            assert!(
                run_collectives(cfg.clone(), pattern)
                    .unwrap_err()
                    .to_string()
                    .contains("exactly two cards")
            );
        }
    }
    Ok(())
}
