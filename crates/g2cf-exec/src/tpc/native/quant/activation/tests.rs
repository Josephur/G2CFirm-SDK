// SPDX-License-Identifier: MIT OR Apache-2.0
use super::{
    bf16::isa::{Inst::*, Math::*},
    *,
};
use crate::{
    arena::Arena,
    tpc::{Cache, KERNEL_BYTES},
};
use std::collections::BTreeSet;

#[test]
fn distinct_packed_images_require_h6_and_their_own_tensor_contract() {
    let mut hashes = BTreeSet::new();
    let pool = Arena::hbm(0x1001_6000_5000_0000, 16 << 20)
        .unwrap()
        .backing();
    let code = pool.subspan(0, KERNEL_BYTES).unwrap();
    let view = |i: u64, dims: &[u32]| {
        Tensor::dense(pool.subspan(i << 20, 1 << 20).unwrap(), dims).unwrap()
    };
    for p in Plan::supported() {
        let mut text = p.emit().unwrap();
        let report = p.verify(&text).unwrap();
        assert!(report.paired_words > 0 && report.vector_registers <= 40);
        assert!(hashes.insert(sha384(&text)));
        let other = Plan {
            gated: !p.gated,
            ..p
        };
        assert!(other.verify(&text).is_err());
        let auth = p.authenticate(Kernel::binary(&text).unwrap()).unwrap();
        assert!(auth.needs_h6() && auth.small_vlm());
        let grid = IndexSpace {
            base: [0; 5],
            grid: [1, 192, 1, 1, 1],
            box_size: [1, 8, 1, 1, 1],
            first_tpc: 0,
        };
        let mut tensors: Vec<_> = (0..p.operands().len())
            .map(|i| view(i as u64 + 1, &[p.lanes, if i == 1 { 1 } else { 192 }]))
            .collect();
        assert!(matches!(
            auth.launch(&[pool], code, &tensors, &[], grid, Cache::Prefetch),
            Err(Error::Sync)
        ));
        let valid = |ts: &[Tensor], g| {
            auth.bind(&[pool], code, ts, &[], g, Cache::Prefetch)
                .is_ok()
        };
        assert!(valid(&tensors, grid));
        let mut bad = grid;
        bad.box_size[1] = 9;
        assert_eq!(valid(&tensors, bad), p.unroll == 1);
        let original = tensors[1];
        tensors[1] = view(2, &[p.lanes, 192]);
        assert!(!valid(&tensors, grid));
        tensors[1] = original;
        tensors[0].stride[1] += 1;
        assert!(!valid(&tensors, grid));
        tensors[0].stride[1] -= 1;
        *tensors.last_mut().unwrap() = tensors[0];
        assert!(!valid(&tensors, grid));
        let mid = text.len() / 2;
        text[mid] ^= 8;
        assert!(p.verify(&text).is_err());
    }
    assert_eq!(hashes.len(), 14);
    assert_eq!(
        hashes.len(),
        include_str!("../activation.sha384").lines().count()
    );
    for (lanes, unroll) in [(64, 1), (128, 0), (128, 3), (256, 8), (512, 1)] {
        assert!(
            Plan {
                gated: false,
                lanes,
                unroll
            }
            .emit()
            .is_err()
        );
    }
}

#[test]
#[ignore = "exhaustive offline qualification, run in release mode"]
fn single_bit_pre_pin_activation() {
    let mut attempts = 0;
    for p in Plan::supported() {
        attempts += bf16::verify::mutations::sweep(
            &p.name(),
            lower::build(p).unwrap(),
            p.emit().unwrap(),
            |code, text| verify::check(p, code, text),
        );
    }
    assert_eq!(attempts, 359_424);
}

#[test]
fn pre_pin_checks_reject_stale_scales_gates_and_cross_row_outputs() {
    let p = Plan {
        gated: true,
        lanes: 256,
        unroll: 4,
    };
    for (old, new) in [
        (Alu(4, Mul16(4, 29)), Alu(4, Mul16(4, 28))),
        (Alu(7, Mul16(7, 15)), Alu(7, Mul16(7, 14))),
        (Alu(16, Neg(0)), Alu(16, Neg(1))),
        (Alu(24, Mac16(20, 0xbbb9)), Alu(24, Mac16(20, 0xbf30))),
        (Store(0, 3, 4), Store(0, 3, 0)),
        (Column(0, 128), Column(0, 0)),
        (Load(2, 2, 14), Load(2, 0, 14)),
    ] {
        let mut code = lower::build(p).unwrap();
        let slot = code
            .body
            .iter_mut()
            .flatten()
            .find(|v| **v == Some(old))
            .unwrap();
        *slot = Some(new);
        let text = code.encode_loop(0, p.unroll).unwrap();
        assert!(
            verify::check(p, &code, &text).is_err(),
            "{old:?} -> {new:?}"
        );
    }
}
