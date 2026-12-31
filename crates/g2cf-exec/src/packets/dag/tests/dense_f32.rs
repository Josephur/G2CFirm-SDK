// SPDX-License-Identifier: MIT OR Apache-2.0
//! Native FP32 batches share one physical MME ordinal across all matrices.
use super::{mixed_pipeline::check_registers, routed_pipeline::read, *};
use crate::tpc::{KernelSpec, Operand};
use g2cf_mme_desc::DenseF32Batch;

mod reuse;
mod updates;

fn slot(i: u64) -> Span {
    span((64 + i * 16) << 20, 16 << 20)
}

pub(super) fn batch(count: u32, dims: [u32; 3], layout: BLayout, [a, b, c]: [Span; 3]) -> Node {
    let [_, k, n] = dims;
    let ldb = if layout == BLayout::Nk { k } else { n };
    let view = |s: Span, stride| Fp32Matrix::new(s.address(), s.bytes(), stride);
    let plan =
        DenseF32Batch::new(count, dims, layout, view(a, k), view(b, ldb), view(c, n)).unwrap();
    assert_eq!(plan.tile_count(), 1);
    Node {
        op: Operation::DenseF32(plan),
        after: vec![],
    }
}

fn stock(nodes: &[Node], buffers: &[Span], kernels: &[KernelBinding]) -> Result<Dag> {
    Dag::new_with_capabilities(
        nodes,
        buffers,
        commands(),
        kernels,
        &pool(),
        None,
        Signaling::Fused {
            table: None,
            depth: 5,
            policy: Fusion::WindowedTiled,
        },
    )
}

// An offline argument contract only. Both tensors have the same physical shape.
pub(super) fn copy_kernel() -> Authenticated<'static> {
    const TEXT: &[u8] = &[0; 32];
    KernelSpec {
        text_sha384: sha384(TEXT),
        operands: &[Operand::Input(Element::F32), Operand::Output(Element::F32)],
        scalar_words: 0,
        validate: |_, _, _| Ok(()),
    }
    .authenticate(Kernel::binary(TEXT).unwrap())
    .unwrap()
}

pub(super) fn copy(auth: &Authenticated<'_>, src: Span, dst: Span, dims: [u32; 3]) -> Node {
    let launch = auth
        .launch(
            &[src, dst, code()],
            code(),
            &[src, dst].map(|s| Tensor::dense(s, &dims).unwrap()),
            &[],
            IndexSpace {
                base: [0; 5],
                grid: [1, 1, dims[2], 1, 1],
                box_size: [1, 1, dims[2].div_ceil(24), 1, 1],
                first_tpc: 0,
            },
            Cache::Prefetch,
        )
        .unwrap();
    Node {
        op: Operation::Tpc(launch),
        after: vec![],
    }
}

// Stacks above 256 members are whole groups of eight. They still use one
// work descriptor and one completion, and rank-three edges cover them.
#[test]
fn stacks_beyond_256_members_keep_one_descriptor_and_whole_edges() {
    let auth = copy_kernel();
    let kernels = [KernelBinding::from_authenticated(code(), &auth)];
    let buffers = [0, 1, 2, 3, 4].map(|i| span((64 + i * 64) << 20, 64 << 20));
    let [src, a, b, c, dst] = buffers;
    for count in [264, 384, 768, 1024] {
        for (dims, layout) in [([64, 128, 64], BLayout::Kn), ([128, 64, 128], BLayout::Nk)] {
            let [m, k, n] = dims;
            let nodes = vec![
                copy(&auth, src, a, [k, m, count]),
                batch(count, dims, layout, [a, b, c]),
                copy(&auth, c, dst, [n, m, count]),
            ];
            let nodes = Dag::with_tiled_dependencies(nodes, &buffers).unwrap();
            assert_eq!(
                (nodes[1].after.as_slice(), nodes[2].after.as_slice()),
                (&[0][..], &[1][..])
            );
            let d = stock(&nodes, &buffers, &kernels).unwrap();
            assert_eq!(
                (d.issued_mme_wds, d.stock_mme_wds, d.increments()),
                (1, 1, 1)
            );
            check_registers(&d, &nodes, &[]);
            // The first half of the stack is a dense subview of one writer.
            let mut partial = nodes.clone();
            partial[2] = copy(&auth, c, dst, [n, m, count / 2]);
            partial[2].after = vec![1];
            let d = stock(&partial, &buffers, &kernels).unwrap();
            assert_eq!(d.issued_mme_wds, 1);
            let mut missing = nodes.clone();
            missing[2].after.clear();
            assert_eq!(
                stock(&missing, &buffers, &kernels).err(),
                Some(PacketError::Address)
            );
        }
    }
}

#[test]
fn rank_three_edges_cover_both_inputs_and_the_entire_result() {
    let auth = copy_kernel();
    let kernels = [KernelBinding::from_authenticated(code(), &auth)];
    let buffers = [0, 1, 2, 3, 4].map(slot);
    let [src, a, b, c, dst] = buffers;
    for count in [1, 48, 96, 192, 256] {
        // Produce B, A, or a single input shared by both sides of a Gram product.
        for (layout, rhs, written, shape) in [
            (BLayout::Kn, b, b, [64, 128, count]),
            (BLayout::Nk, b, a, [128, 64, count]),
            (BLayout::Nk, a, a, [128, 64, count]),
        ] {
            let nodes = vec![
                copy(&auth, src, written, shape),
                batch(count, [64, 128, 64], layout, [a, rhs, c]),
                copy(&auth, c, dst, [64, 64, count]),
            ];
            let nodes = Dag::with_tiled_dependencies(nodes, &buffers).unwrap();
            assert_eq!(nodes[1].after, [0]);
            assert_eq!(nodes[2].after, [1]);
            let d = stock(&nodes, &buffers, &kernels).unwrap();
            assert_eq!(
                (d.issued_mme_wds, d.stock_mme_wds, d.increments()),
                (1, 1, 1)
            );
            check_registers(&d, &nodes, &[]);
            let Dispatch::Pipeline([m, t]) = d.dispatches[0] else {
                panic!("expected a mixed list")
            };
            let mw = read(&d, m.0.context.unwrap(), 9);
            let tw = read(&d, t.0.context.unwrap(), 44);
            assert_eq!((mw[1] >> 24 & 3, mw[2]), (1, 32));
            assert_eq!((tw[37] >> 16 & 3, tw[39]), (2, 1 << 16));
            for edge in [1, 2] {
                let mut missing = nodes.clone();
                missing[edge].after.clear();
                assert_eq!(
                    stock(&missing, &buffers, &kernels).err(),
                    Some(PacketError::Address)
                );
            }
        }
    }
}

#[test]
fn only_stock_windows_admit_owned_single_assignment_batches() {
    let buffers = [0, 1, 2, 3, 4].map(slot);
    let [a, b, c, x, y] = buffers;
    let one = [batch(256, [128; 3], BLayout::Nk, [a, b, c])];
    let d = stock(&one, &buffers, &[]).unwrap();
    assert_eq!((d.issued_mme_wds, d.increments()), (1, 1));
    check_registers(&d, &one, &[]);
    assert_eq!(
        Dag::new(&one, &buffers, commands(), &[], &pool()).err(),
        Some(PacketError::Sync)
    );
    assert_eq!(
        Dag::new_tiled_mixed_pipeline(&one, &buffers, commands(), &[], &pool()).err(),
        Some(PacketError::Sync)
    );

    let reject = |nodes: &[Node], owned: &[Span]| {
        assert_eq!(
            Dag::with_tiled_dependencies(nodes.to_vec(), owned).err(),
            Some(PacketError::Address)
        );
        assert_eq!(stock(nodes, owned, &[]).err(), Some(PacketError::Address));
    };
    // Only the last cache line in the last B matrix is outside ownership.
    reject(&one, &[a, b.subspan(0, b.bytes() - 128).unwrap(), c]);
    // An explicit edge cannot authorize overwriting an earlier input.
    let last = c.subspan(c.bytes() - 65536, 65536).unwrap();
    let mut conflict = [
        batch(1, [128; 3], BLayout::Kn, [last, x, y]),
        one[0].clone(),
    ];
    conflict[1].after.push(0);
    reject(&conflict, &buffers);
}

#[test]
fn mixed_register_deltas_and_waits_use_the_physical_list_ordinal() {
    let auth = copy_kernel();
    let kernels = [KernelBinding::from_authenticated(code(), &auth)];
    let outputs = span(128 << 20, 128 << 20);
    let output = |i: usize| outputs.subspan((i as u64) << 20, 1 << 20).unwrap();
    let buffers = [data(), slot(0), slot(1), outputs];
    let mut nodes: Vec<_> = (0..66)
        .map(|i| match i {
            0 | 2 | 65 => product(0, 1, 2 + i, vec![]),
            _ if i % 2 == 0 => {
                let v = |s: Span, width| Fp32Matrix::new(s.address(), s.bytes(), width);
                let g = DenseF32Batch::transposed_a(
                    48,
                    [64, 128, 64],
                    BLayout::Nk,
                    v(slot(0), 64),
                    v(slot(1), 128),
                    v(output(i), 64),
                )
                .unwrap();
                Node {
                    op: Operation::DenseF32(g),
                    after: vec![],
                }
            }
            _ => batch(48, [64; 3], BLayout::Kn, [slot(0), slot(1), output(i)]),
        })
        .collect();
    nodes.insert(64, copy(&auth, output(63), output(67), [64, 64, 48]));
    let nodes = Dag::with_tiled_dependencies(nodes, &buffers).unwrap();
    assert_eq!(nodes[64].after, [63]);
    let d = stock(&nodes, &buffers, &kernels).unwrap();
    assert_eq!(
        (d.issued_mme_wds, d.stock_mme_wds, d.increments()),
        (66, 66, 2)
    );
    assert_eq!(d.dispatch_nodes(0).unwrap(), (0..65).collect::<Vec<_>>());
    assert_eq!(d.dispatch_nodes(1).unwrap(), [65, 66]);
    check_registers(&d, &nodes, &[]);
    let Dispatch::Pipeline([_, t]) = d.dispatches[0] else {
        panic!("missing consumer in first list")
    };
    let tw = read(&d, t.0.context.unwrap(), 22);
    assert_eq!((tw[15] >> 16 & 3, tw[17]), (2, 64 << 16));
}

#[test]
fn same_stack_consumer_waits_for_one_batch_or_every_disjoint_member() {
    let auth = copy_kernel();
    let kernels = [KernelBinding::from_authenticated(code(), &auth)];
    let buffers = [0, 1, 2, 3].map(slot);
    let [a, b, c, dst] = buffers;
    let count = 48;
    let shape = [64, 128, 64];
    let full = batch(count, shape, BLayout::Kn, [a, b, c]);
    let Operation::DenseF32(plan) = &full.op else {
        unreachable!()
    };
    let member = |i| {
        let mut views = [a, b, c];
        for (view, matrix) in views.iter_mut().zip(plan.member(i).unwrap()) {
            *view = view
                .subspan(matrix.address - view.address(), matrix.bytes)
                .unwrap();
        }
        batch(1, shape, BLayout::Kn, views)
    };
    let whole = copy(&auth, c, dst, [64, 64, count]);
    for writers in [1, count] {
        let mut nodes = if writers == 1 {
            vec![full.clone()]
        } else {
            (0..count).map(member).collect()
        };
        nodes.push(whole.clone());
        let nodes = Dag::with_tiled_dependencies(nodes, &buffers).unwrap();
        assert!(
            nodes
                .last()
                .unwrap()
                .after
                .iter()
                .copied()
                .eq(0..writers as usize)
        );
        let d = stock(&nodes, &buffers, &kernels).unwrap();
        assert_eq!((d.issued_mme_wds, d.increments()), (writers, 1));
        check_registers(&d, &nodes, &[]);
        let Dispatch::Pipeline([_, t]) = d.dispatches[0] else {
            panic!("expected a mixed list")
        };
        let context = read(&d, t.0.context.unwrap(), 22);
        assert_eq!(context[17], writers << 16);
    }
    // The read needs complete coverage, including both endpoints.
    for missing in [0, 11, count - 1] {
        let mut nodes: Vec<_> = (0..count).filter(|&i| i != missing).map(member).collect();
        nodes.push(whole.clone());
        assert_eq!(
            Dag::with_tiled_dependencies(nodes, &buffers).err(),
            Some(PacketError::Address)
        );
    }
}

#[test]
fn sram_dense_f32_batches_validate_and_replay_in_stock_windows() {
    let auth = copy_kernel();
    let kernels = [KernelBinding::from_authenticated(code(), &auth)];
    let hot = crate::arena::Arena::sram(
        crate::arena::SRAM_BYTES - crate::arena::SCAL_BARRIER_BYTES,
    )
    .unwrap()
    .backing();
    let hbm_src = slot(0);
    let hbm_dst = slot(1);
    let sram_a = hot.subspan(0, 4 << 20).unwrap();
    let sram_b = hot.subspan(4 << 20, 4 << 20).unwrap();
    let sram_c = hot.subspan(8 << 20, 4 << 20).unwrap();
    let buffers = [hbm_src, hbm_dst, hot];

    for layout in [BLayout::Kn, BLayout::Nk] {
        let dims @ [m, k, n] = [128, 64, 128];
        let count = 16;
        let nodes = vec![
            copy(&auth, hbm_src, sram_a, [k, m, count]),
            batch(count, dims, layout, [sram_a, sram_b, sram_c]),
            copy(&auth, sram_c, hbm_dst, [n, m, count]),
        ];
        let nodes = Dag::with_tiled_dependencies(nodes, &buffers).unwrap();
        assert_eq!(
            (nodes[1].after.as_slice(), nodes[2].after.as_slice()),
            (&[0][..], &[1][..])
        );
        let d = stock(&nodes, &buffers, &kernels).unwrap();
        assert_eq!(
            (d.issued_mme_wds, d.stock_mme_wds, d.increments()),
            (1, 1, 1)
        );
        check_registers(&d, &nodes, &[]);

        // Without the SRAM allocation in `buffers`, validation refuses the DAG.
        assert_eq!(
            Dag::with_tiled_dependencies(nodes.clone(), &[hbm_src, hbm_dst]).err(),
            Some(PacketError::Address)
        );
        assert_eq!(
            stock(&nodes, &[hbm_src, hbm_dst], &kernels).err(),
            Some(PacketError::Address)
        );

        // Missing the dependency edge in SRAM is refused as a hazard.
        let mut missing = nodes.clone();
        missing[2].after.clear();
        assert_eq!(
            stock(&missing, &buffers, &kernels).err(),
            Some(PacketError::Address)
        );
    }

    // An SRAM operand extending into the reserved 2 KiB SCAL barrier at the
    // top of SRAM is refused by the DAG validator.
    let bytes = 4 * 128 * 64 * 8u64;
    let barrier_c = Fp32Matrix::new(
        g2cf_proto::mem_map::SRAM_BASE_ADDR + g2cf_proto::mem_map::SRAM_SIZE - bytes,
        bytes,
        64,
    );
    let barrier_plan = DenseF32Batch::new(
        8,
        [128, 64, 64],
        BLayout::Kn,
        Fp32Matrix::new(sram_a.address(), sram_a.bytes(), 64),
        Fp32Matrix::new(sram_b.address(), sram_b.bytes(), 64),
        barrier_c,
    )
    .unwrap();
    let bad = [Node {
        op: Operation::DenseF32(barrier_plan),
        after: vec![],
    }];
    assert_eq!(
        stock(&bad, &buffers, &kernels).err(),
        Some(PacketError::Address)
    );
}
