// SPDX-License-Identifier: MIT OR Apache-2.0
//! Which programs may leave the active Compact table in place.
use super::*;
use crate::packets::dag::EdmaTransfer;

#[test]
fn only_programs_without_mme_descriptors_leave_the_table() {
    let mut state = make_compact_state(HBM_BASE, 16 << 20, 4 << 20);
    let kernel = table_free_kernel();
    let staged = stage_offline(&mut state, &kernel);
    let mut hbm = || state.alloc_data(Memory::Hbm, 8192, PAGE).unwrap();
    let [a, b, c, x, y, z] = std::array::from_fn(|_| hbm());
    let routes = state.alloc_compact_routes(256).unwrap();
    let tpc = Operation::Tpc(
        state
            .bind_tpc_launch(
                staged,
                &kernel,
                &[x, y].map(|v| Tensor::dense(v.span(), &[128, 32]).unwrap()),
                &[0x4000],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, 32, 1, 1, 1],
                    box_size: [1, 2, 1, 1, 1],
                    first_tpc: 0,
                },
                Cache::Prefetch,
            )
            .unwrap(),
    );
    let edma =
        Operation::Edma(EdmaTransfer::linear(x.span(), z.span(), 8192, Element::U8).unwrap());
    let [pa, pb, pc] = [a, b, c].map(|v| v.address());
    let gemm = Operation::Gemm(Gemm::contiguous(64, 64, 64, Input::Bf16, pa, pb, pc).unwrap());
    let train = Operation::CompactMme(
        state
            .bind_compact_train(
                64,
                64,
                1,
                64,
                &[(64, Input::Bf16)],
                a.span(),
                b.span(),
                1,
                8192,
                c.span(),
                routes.span(),
            )
            .unwrap(),
    );
    for (ops, idle) in [
        (vec![&tpc], true),
        (vec![&edma], true),
        (vec![&tpc, &edma], true),
        (vec![&gemm], false),
        (vec![&tpc, &gemm], false),
        (vec![&train], false),
        (vec![&tpc, &train], false),
    ] {
        let nodes: Vec<_> = ops
            .iter()
            .enumerate()
            .map(|(i, &op)| Node {
                op: op.clone(),
                after: i.checked_sub(1).into_iter().collect(),
            })
            .collect();
        let p = prepare_offline(&mut state, &nodes).unwrap();
        assert_eq!(leaves_mme_idle(&p.graph), idle, "{} nodes", nodes.len());
        state.release_prepared(p).unwrap();
    }
}
