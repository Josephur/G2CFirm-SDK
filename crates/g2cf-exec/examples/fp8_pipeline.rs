// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compile two stock Gaudi 2 graphs offline. No driver, device or firmware files.
//! Run with `cargo run --locked -p g2cf-exec --example fp8_pipeline`.

use g2cf_exec::{
    arena::{Arena, CACHE_LINE, SRAM_BYTES},
    kernel::Kernel,
    packets::{
        SyncPool,
        dag::{Dag, EdmaTransfer, Node, Operation},
    },
    tpc::{
        Cache, Element, IndexSpace, KERNEL_BYTES, Tensor,
        native::quant::{Operation::F32CastScale, Plan, reference},
    },
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp8Matrix, Fp32Gemm, Fp32Matrix, Gemm};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Synthetic resources. A live owner must supply its own pools and addresses.
    let mut hbm = Arena::hbm(0x1001_6000_5000_0000, 2 << 20)?;
    let mut sram = Arena::sram(SRAM_BYTES)?;
    let sync = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24)?;
    let commands = hbm.persistent(256 << 10, 4096)?;
    let code = hbm.persistent(KERNEL_BYTES, KERNEL_BYTES)?;
    let (m, k, n) = (24u32, 512u32, 256u32);
    let a = hbm.persistent(u64::from(m * k), CACHE_LINE)?;
    let b = hbm.persistent(u64::from(k * n), CACHE_LINE)?;
    let c = hbm.persistent(u64::from(m * n * 4), CACHE_LINE)?;
    let scale = hbm.persistent(u64::from(n * 2), CACHE_LINE)?;
    let y = hbm.persistent(u64::from(m * n * 2), CACHE_LINE)?;
    let bank = sram.scratch(b.bytes(), CACHE_LINE)?;
    let data = [a, b, c, scale, y, bank];

    // One authenticated TPC launch casts the FP32 result to BF16, then
    // multiplies by a shared BF16 vector. Tensor dimensions are fastest first.
    let plan = Plan {
        kernel: F32CastScale,
        lanes: n,
        unroll: 1,
    };
    let text = plan.emit()?;
    let kernel = plan.authenticate(Kernel::binary(&text)?)?;
    let mut damaged = text.clone();
    damaged[0] ^= 1;
    assert!(plan.authenticate(Kernel::binary(&damaged)?).is_err());

    // Halfway between two BF16 values. Rounding to 1 before scaling gives 3.
    let x = (1.0_f32 + 1.0 / 256.0).to_le_bytes().repeat(n as usize);
    let three = 0x4040_u16.to_le_bytes().repeat(n as usize);
    let mut result = vec![0; three.len()];
    reference::row(plan, &[&x, &three], &mut result)?;
    assert_eq!(result, three);

    let tensors = [
        Tensor::dense(c, &[n, m])?,
        Tensor::dense(scale, &[n])?,
        Tensor::dense(y, &[n, m])?,
    ];
    let space = IndexSpace {
        base: [0; 5],
        grid: [1, m, 1, 1, 1],
        box_size: [1; 5],
        first_tpc: 0,
    };
    let owned = [code, c, scale, y];
    let launch = kernel.launch(&owned, code, &tensors, &[], space, Cache::Prefetch)?;
    let post = Operation::Tpc(launch);
    let kernels = [(code, &kernel)];
    let node = |op, after| Node { op, after };

    // A physical row of B spans N elements in Kn order or K in Nk order.
    // Biases are per operand. Store BF16 directly if no postprocessing is needed.
    let lhs = Fp8Matrix::new(a.address(), a.bytes(), k, 11);
    let fp32 = Fp32Matrix::new(c.address(), c.bytes(), n);
    let bf16 = Bf16Matrix::new(y.address(), y.bytes(), n);
    for (layout, pitch) in [(BLayout::Kn, n), (BLayout::Nk, k)] {
        let rhs = Fp8Matrix::new(b.address(), b.bytes(), pitch, 7);
        let plain = Gemm::fp8_143(m, k, n, layout, lhs, rhs, bf16)?;
        let product = Fp32Gemm::fp8_143(m, k, n, layout, lhs, rhs, fp32)?;
        assert_eq!(plain.matrix_spans()[2].1, y.bytes());
        assert_eq!(product.matrix_spans()[2].1, c.bytes());
        let mut short = rhs;
        short.bytes -= 1;
        assert!(Fp32Gemm::fp8_143(m, k, n, layout, lhs, short, fp32).is_err());
        let mut invalid = rhs;
        invalid.bias = 8; // Only 3, 7, 11 and 15 are supported.
        assert!(Gemm::fp8_143(m, k, n, layout, lhs, invalid, bf16).is_err());

        let direct = [
            node(Operation::Fp32(product), vec![]),
            node(post.clone(), vec![0]),
        ];
        let dag = Dag::new_pipelined_short(&direct, &data, commands, &kernels, &sync)?;
        assert_eq!(dag.increments(), 1);
        assert!(dag.edma_issues()?.is_empty());

        // Mandatory SRAM copy. Both MME engines must wait for all five ranks.
        let copy = EdmaTransfer::linear(b, bank, k * n, Element::Fp8_143)?;
        let resident = product.with_b_address(bank.address())?;
        let mut staged = [
            node(Operation::Edma(copy), vec![]),
            node(Operation::Fp32(resident), vec![0]),
            node(post.clone(), vec![1]),
        ];
        let compile =
            |nodes: &[Node]| Dag::new_edma_retiring(nodes, &data, commands, &kernels, &sync);
        let dag = compile(&staged)?;
        assert_eq!((dag.increments(), dag.three_way_dispatches()), (1, 1));
        assert_eq!(dag.edma_workers(), 5);
        assert_eq!(dag.edma_counters(), [0, 0]); // Both MME readers gated, receipts consumed.
        let host = Dag::new_edma_pipeline(&staged, &data, commands, &kernels, &sync)?;
        assert_eq!(host.edma_counters(), [5, 0]); // Host clears the receipts after drain.
        let issues = dag.edma_issues()?;
        assert_eq!(issues, host.edma_issues()?);
        let mut bytes = 0;
        for packet in issues {
            assert_eq!(packet.src, b.address() + bytes);
            assert_eq!(packet.dst, bank.address() + bytes);
            bytes += u64::from(packet.bytes);
        }
        assert_eq!(bytes, b.bytes());
        staged[1].after.clear();
        assert!(compile(&staged).is_err());
        println!("{layout:?} compiled direct HBM and a {bytes}-byte SRAM copy");
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use g2cf_exec::runtime::{dag::WeightPlacement, scheduler_program};
        use std::time::Duration;

        // Optional scratch only. Replace these illustrative times with measured
        // end-to-end times for the same graph, wait policy and reuse interval.
        let direct = Duration::from_micros(10);
        let mut choices = [WeightPlacement {
            bindings: &[[b, bank]],
            fill: Duration::from_micros(12),
            resident: Duration::from_micros(8),
            fills: 1,
        }];
        assert_eq!(WeightPlacement::fastest(direct, 1, &choices)?, None);
        assert_eq!(WeightPlacement::fastest(direct, 2, &choices)?, None); // Tie.
        assert_eq!(WeightPlacement::fastest(direct, 3, &choices)?, Some(0));
        choices[0].fills = 3; // Input changes on every call.
        assert_eq!(WeightPlacement::fastest(direct, 3, &choices)?, None);

        // Separate opt-in scheduler. false skips the live environment check.
        scheduler_program::preflight(false)?;
    }
    Ok(())
}
