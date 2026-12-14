// SPDX-License-Identifier: MIT OR Apache-2.0
use super::{
    super::bf16::isa::{Inst::*, Math::*, Pack, Unpack},
    *,
};
use crate::{
    arena::{Arena, SRAM_BYTES},
    tpc::{Cache, IndexSpace, KERNEL_BYTES, Tensor},
};
use g2cf_proto::crypto::sha256;
use std::collections::BTreeSet;

fn plan(kernel: Operation, unroll: u8) -> Plan {
    Plan {
        kernel,
        lanes: if kernel.unpack() { 512 } else { 256 },
        unroll,
    }
}

#[test]
fn packed_weight_defaults_cover_the_last_box_and_bound_the_grid() {
    for kernel in [I4Bf16, U4Bf16, I4Fp8, U4Fp8] {
        for (rows, boxes, unroll) in [
            (48_960, 2_040, 8),
            (568, 24, 8),
            (564, 24, 4),
            (264, 12, 4),
            (562, 24, 2),
            (240, 10, 2),
            (561, 24, 1),
            (216, 9, 1),
        ] {
            assert_eq!(
                Plan::packed_weights(kernel, rows, boxes).unwrap(),
                plan(kernel, unroll)
            );
        }
        for (rows, width) in [(0, 0), (1, 0), (1, 2), (25, 1), (i32::MAX as u32, 1 << 30)] {
            assert!(Plan::packed_weights(kernel, rows, width).is_err());
        }
    }
    assert!(Plan::packed_weights(Dot, 24, 1).is_err());
}

#[test]
fn every_image_round_trips_only_with_its_own_contract_and_pin() {
    let mut pins = BTreeSet::new();
    for p in Plan::supported().chain(Plan::wide()) {
        let text = p.emit().unwrap();
        let report = p.verify(&text).unwrap();
        assert!(report.paired_words > 0 && report.vector_registers <= 40);
        assert_eq!(p.kernel.identify(&text).unwrap(), p);
        assert!(pins.insert(sha384(&text)));
        let image = Kernel::binary(&text).unwrap();
        assert!(!p.authenticate(image).unwrap().needs_h6());
        assert_eq!(
            p.authenticate_words(Kernel::binary(&text).unwrap()).is_ok(),
            p.kernel.unpack()
        );
        assert_eq!(
            p.authenticate_scalar(Kernel::binary(&text).unwrap())
                .is_ok(),
            p.kernel == Dot
        );
        for byte in [0, text.len() / 2, text.len() - 1] {
            let mut broken = text.clone();
            broken[byte] ^= 0x40;
            assert!(p.verify(&broken).is_err(), "{p:?}, byte {byte}");
        }
        let mut padded = text.clone();
        padded.extend([0; 32]);
        assert!(p.verify(&padded).is_err());
    }
    assert_eq!(pins.len(), 148);
    assert_eq!(Plan::supported().count(), 88);
    assert_eq!(Plan::wide().count(), 60);
    assert_eq!(include_str!("manifest.sha384").lines().count(), 88);
    assert_eq!(include_str!("wide.sha384").lines().count(), 60);
    for (kernel, lanes, unroll) in [
        (Bf16Quant, 768, 1),
        (Fp8ScaleAdd, 512, 8),
        (F32Quant, 4096, 1),
        (Fp8ScaleBias, 4096, 1),
        (Bf16Scale, 4096, 4),
        (F32CastScale, 2048, 8),
    ] {
        assert!(
            Plan {
                kernel,
                lanes,
                unroll
            }
            .emit()
            .is_err()
        );
    }
    assert!(plan(Bf16Quant, 3).emit().is_err());
    assert!(
        Plan {
            lanes: 256,
            ..plan(I4Bf16, 1)
        }
        .emit()
        .is_err()
    );
    assert!(
        Plan {
            lanes: 4096,
            ..plan(Dot, 1)
        }
        .emit()
        .is_err()
    );
}

#[test]
fn decoder_checks_swizzles_register_groups_and_hazards_before_the_pin() {
    let reject = |p: Plan, old, new| {
        let mut code = lower::build(p).unwrap();
        let which = code
            .constants
            .iter_mut()
            .chain(&mut code.body)
            .flat_map(|b| b.iter_mut())
            .find(|v| **v == Some(old))
            .unwrap();
        *which = new;
        let bytes = code.encode_loop(0, p.unroll).unwrap();
        assert!(
            verify::check(p, &code, &bytes).is_err(),
            "{p:?}, {old:?} -> {new:?}"
        );
    };
    reject(
        plan(Fp8ScaleAdd, 4),
        LoadUnpack(0, 0, 0, Unpack::Byte),
        Some(Load(0, 0, 0)),
    );
    reject(
        plan(F32Quant, 2),
        StorePack(0, 2, 0, Pack::WordToByte),
        Some(StorePack(0, 2, 0, Pack::HalfToByte)),
    );
    reject(
        plan(F32Quant, 1),
        Alu(0, ClipF32(0)),
        Some(Alu(0, ClipF32(1))),
    );
    reject(plan(F32Quant, 1), Load(0, 0, 3), None);
    reject(plan(Bf16ScaleBias, 2), Load(0, 2, 39), Some(Load(0, 2, 38)));
    reject(plan(Bf16ScaleAdd, 2), Load(0, 2, 32), Some(Load(0, 2, 36)));
    reject(plan(Dot, 1), Clear(1), None);
    reject(plan(I4Bf16, 1), Alu(4, DualGroup(3, 0x50)), None);
    reject(plan(U4Fp8, 1), Column(0, 256), Some(Column(0, 128)));
    // These substitutions retain initialized sources, issue distances and
    // tensor coverage. Check the decoded arithmetic even with a matching
    // (mutated) lowering and without a SHA-384 comparison.
    reject(
        plan(Bf16Scale, 1),
        Alu(0, Mul16(0, 36)),
        Some(Alu(0, Add16(0, 36))),
    );
    reject(
        plan(F32Quant, 1),
        Alu(0, Mul(0, 36)),
        Some(Alu(0, Mul(0, 37))),
    );
    reject(
        plan(Fp8Scale, 1),
        Alu(1, Mul16(1, 37)),
        Some(Alu(1, Mul16(1, 36))),
    );
    reject(
        plan(F32Cast, 1),
        StorePack(0, 1, 2, Pack::WordToHalf),
        Some(StorePack(0, 1, 0, Pack::WordToHalf)),
    );
    reject(
        plan(I4Bf16, 1),
        Alu(0, SignedNibbles(0)),
        Some(Alu(0, UnsignedNibbles(0))),
    );
    reject(
        plan(U4Bf16, 1),
        Alu(4, DualGroup(3, 0x50)),
        Some(Alu(4, DualGroup(3, 0xfa))),
    );
    reject(
        plan(U4Fp8, 1),
        Alu(11, Shuffle16(11, 39)),
        Some(Alu(11, Shuffle16(11, 38))),
    );
    reject(
        plan(Dot, 1),
        Alu(0, DotAcc16(20, 24)),
        Some(Alu(0, DotAcc16(20, 25))),
    );
    reject(
        plan(Dot, 1),
        Alu(1, DualGroup(0, 0xb1)),
        Some(Alu(1, DualGroup(0, 0x4e))),
    );
    // Repeating the first scale vector in the last 256-channel slice
    // would preserve all addresses, types and initialized operands.
    reject(
        Plan {
            lanes: 4096,
            ..plan(Bf16Scale, 2)
        },
        Alu(0, Mul16(0, 38)),
        Some(Alu(0, Mul16(0, 8))),
    );
    let p = plan(F32Quant, 1);
    let mut code = lower::build(p).unwrap();
    let at = code
        .body
        .iter()
        .position(|b| b[2] == Some(Alu(0, ClipF32(0))))
        .unwrap();
    assert!(code.body[at - 1][2].is_none());
    code.body[at - 1][2] = code.body[at][2].take();
    let text = code.encode_loop(0, 1).unwrap();
    assert!(verify::check(p, &code, &text).is_err());
}

#[test]
#[ignore = "exhaustive offline qualification, run in release mode"]
fn single_bit_pre_pin_quant() {
    let mut attempts = 0;
    for p in Plan::supported().chain(Plan::wide()) {
        attempts += super::super::bf16::verify::mutations::sweep(
            &p.name(),
            lower::build(p).unwrap(),
            p.emit().unwrap(),
            |code, text| verify::check(p, code, text),
        );
    }
    assert_eq!(attempts, 3_242_240);
}

#[test]
fn pre_pin_checks_reject_duplicate_registers_and_wrong_row_resets() {
    // A different register can contain the same copied value. Similarly,
    // a later column write can mask the effects of resetting a wrong row.
    // Test each occurrence independently, including reused register banks.
    for (p, old, new) in [
        (
            plan(I4Bf16, 1),
            Alu(10, Shuffle16(10, 38)),
            Alu(10, Shuffle16(2, 38)),
        ),
        (
            plan(U4Bf16, 8),
            Alu(3, ExpandGroup(3, 0)),
            Alu(3, ExpandGroup(1, 0)),
        ),
        (
            Plan {
                lanes: 512,
                ..plan(Bf16Scale, 8)
            },
            Column(0, 0),
            Column(4, 0),
        ),
    ] {
        let mut code = lower::build(p).unwrap();
        let mut changed = 0;
        for i in 0..code.body.len() {
            if let Some(slot) = code.body[i].iter().position(|&op| op == Some(old)) {
                code.body[i][slot] = Some(new);
                let text = code.encode_loop(0, p.unroll).unwrap();
                assert!(verify::check(p, &code, &text).is_err(), "{p:?} at {i}");
                code.body[i][slot] = Some(old);
                changed += 1;
            }
        }
        assert_ne!(changed, 0);
    }
}

#[test]
fn binding_rejects_broadcast_aliases_short_rows_and_wrong_storage_type() {
    let h = Arena::hbm(0x1001_6000_5000_0000, 16 << 20)
        .unwrap()
        .backing();
    let s = Arena::sram(SRAM_BYTES).unwrap().backing();
    let code = h.subspan(0, KERNEL_BYTES).unwrap();
    let mut grid = IndexSpace {
        base: [0; 5],
        grid: [1, 192, 1, 1, 1],
        box_size: [1, 8, 1, 1, 1],
        first_tpc: 0,
    };
    let p = plan(Fp8ScaleBias, 8);
    let text = p.emit().unwrap();
    let auth = p.authenticate(Kernel::binary(&text).unwrap()).unwrap();
    let input =
        |i: u64, dims: &[u32]| Tensor::dense(h.subspan(i << 20, 1 << 20).unwrap(), dims).unwrap();
    let mut tensors = [
        input(1, &[256, 192]),
        input(2, &[256]),
        input(3, &[256]),
        Tensor::dense(s, &[256, 192]).unwrap(),
    ];
    let launch = |t: &[Tensor], grid| auth.launch(&[h, s], code, t, &[], grid, Cache::Prefetch);
    assert!(launch(&tensors, grid).is_ok());
    tensors[2] = input(3, &[256, 192]);
    assert!(launch(&tensors, grid).is_err());
    tensors[2] = input(3, &[256]);
    tensors[3].buffer = tensors[0].buffer;
    assert!(launch(&tensors, grid).is_err());
    tensors[3].buffer = s;
    grid.box_size[1] = 9;
    assert!(launch(&tensors, grid).is_err());
    grid.box_size[1] = 8;
    let p = plan(U4Fp8, 8);
    let text = p.emit().unwrap();
    let bytes = p.authenticate(Kernel::binary(&text).unwrap()).unwrap();
    let words = p
        .authenticate_words(Kernel::binary(&text).unwrap())
        .unwrap();
    let mut unpack = [
        input(1, &[64, 192]),
        input(2, &[4, 192]),
        Tensor::dense(s, &[512, 192]).unwrap(),
    ];
    assert!(
        words
            .launch(&[h, s], code, &unpack, &[], grid, Cache::Prefetch)
            .is_ok()
    );
    assert!(
        bytes
            .launch(&[h, s], code, &unpack, &[], grid, Cache::Prefetch)
            .is_err()
    );
    unpack[0] = input(1, &[256, 192]);
    assert!(
        bytes
            .launch(&[h, s], code, &unpack, &[], grid, Cache::Prefetch)
            .is_ok()
    );
    unpack[1] = input(2, &[3, 192]);
    assert!(
        bytes
            .launch(&[h, s], code, &unpack, &[], grid, Cache::Prefetch)
            .is_err()
    );
}

#[test]
fn fp8_rounding_matches_all_bf16_words_and_every_fp32_halfway_boundary() {
    use reference::{decode_fp8_143 as decode, fp8_143 as encode};
    for x in 0u8..=255 {
        let expected = match x & 127 {
            0..=119 => x,
            120 => (x & 128) | 119,
            _ => 127,
        };
        assert_eq!(encode(decode(x)), expected);
    }
    assert_eq!(decode(1), 1.0 / 512.0);
    assert_eq!(decode(0x77), 240.0);
    assert_eq!(decode(0x80).to_bits(), 0x8000_0000);
    for low in 0..119 {
        let mid = (decode(low) + decode(low + 1)) * 0.5;
        for (value, want) in [
            (f32::from_bits(mid.to_bits() - 1), low),
            (mid, low + (low & 1)),
            (f32::from_bits(mid.to_bits() + 1), low + 1),
        ] {
            assert_eq!(encode(value), want);
            assert_eq!(encode(-value), want | 128);
        }
    }
    // Reference from midpoints computed in f64, without exponent rebiasing.
    let edges: Vec<_> = (0..119)
        .map(|i| f64::from(decode(i) + decode(i + 1)) * 0.5)
        .collect();
    for word in 0..=u16::MAX {
        let x = f32::from_bits(u32::from(word) << 16);
        let mag = f64::from(x.abs());
        let index = edges.partition_point(|v| *v < mag);
        let rounded = index + usize::from(index % 2 == 1 && edges.get(index) == Some(&mag));
        let expected = if x.is_nan() {
            0x7f
        } else {
            (word >> 8) as u8 & 0x80 | rounded as u8
        };
        assert_eq!(encode(x), expected, "{word:#06x}");
    }
}

fn digest(bytes: &[u8]) -> String {
    sha256(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn scalar_reference_matches_linear_vendor_simulator_controls() {
    // Independent TPC-C SW_LINEAR conversion and scale/broadcast controls.
    let x: Vec<u8> = (0..=255).collect();
    let mut cast = [0; 512];
    reference::row(plan(Fp8Cast, 1), &[&x], &mut cast).unwrap();
    assert_eq!(
        digest(&cast),
        "53879b9ceed125a8badce13d6108b54cae7334355c6a77edd552dbf563602507"
    );
    let scales: Vec<u8> = [0x3f80u16, 0x4000, 0x4080, 0x4100]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    for (op, hash) in [
        (
            I4Bf16,
            "3cdbb0d229669c5063105880f2fd1b6d3f4d050bf3b2accaadec0339710f1a49",
        ),
        (
            U4Bf16,
            "6ff2355af1b33cb747c61267a301a331d35913b1e16dce14ce3027f3c5223a47",
        ),
    ] {
        let mut y = [0; 1024];
        reference::row(plan(op, 1), &[&x, &scales], &mut y).unwrap();
        assert_eq!(digest(&y), hash);
        assert!(reference::row(plan(op, 1), &[&x, &scales[..7]], &mut y).is_err());
        assert!(reference::row(plan(op, 1), &[&x, &scales], &mut y[..1023]).is_err());
    }
}

#[test]
fn dot_output_is_replicated_and_includes_every_chunk() {
    let x: Vec<_> = (0..2048)
        .flat_map(|i| crate::golden::bf16((i % 31) as f32).to_le_bytes())
        .collect();
    let y: Vec<_> = (0..2048)
        .flat_map(|i| crate::golden::bf16((i % 7) as f32 - 2.0).to_le_bytes())
        .collect();
    for lanes in [128, 256, 512, 1024, 2048] {
        let p = Plan {
            kernel: Dot,
            lanes,
            unroll: 8,
        };
        let expected = (0..lanes)
            .map(|i| ((i % 31) as f32) * ((i % 7) as f32 - 2.0))
            .sum::<f32>();
        let mut result = [0; 256];
        let len = 2 * lanes as usize;
        reference::row(p, &[&x[..len], &y[..len]], &mut result).unwrap();
        assert!(result.chunks_exact(4).all(|v| v == expected.to_le_bytes()));
        assert_eq!(
            reference::dot_scalar(p, &x[..len], &y[..len]).unwrap(),
            expected.to_bits()
        );
        assert!(reference::dot_scalar(p, &x[..len - 1], &y[..len]).is_err());
    }
}

#[test]
fn scalar_dot_binds_only_one_lane_and_separates_worker_lines() {
    let p = plan(Dot, 8);
    let text = p.emit().unwrap();
    let scalar = p
        .authenticate_scalar(Kernel::binary(&text).unwrap())
        .unwrap();
    let repeated = p.authenticate(Kernel::binary(&text).unwrap()).unwrap();
    let pool = Arena::hbm(0x1001_6000_5000_0000, 16 << 20)
        .unwrap()
        .backing();
    let code = pool.subspan(0, KERNEL_BYTES).unwrap();
    let view = |i: u64, dims: &[u32]| {
        Tensor::dense(pool.subspan(i << 20, 1 << 20).unwrap(), dims).unwrap()
    };
    let mut tensors = [view(1, &[256, 192]), view(2, &[256]), view(3, &[1, 192])];
    let valid = |k: &crate::tpc::Authenticated<'_>, t: &[Tensor], box_rows| {
        let grid = IndexSpace {
            base: [0; 5],
            grid: [1, 192, 1, 1, 1],
            box_size: [1, box_rows, 1, 1, 1],
            first_tpc: 0,
        };
        k.launch(&[pool], code, t, &[], grid, Cache::Prefetch)
            .is_ok()
    };
    assert!(valid(&scalar, &tensors, 32));
    assert!(!valid(&repeated, &tensors, 32));
    assert!(!valid(&scalar, &tensors, 8));
    tensors[2].stride[1] = 31;
    assert!(!valid(&scalar, &tensors, 8));
    tensors[2].stride[1] = 32;
    assert!(valid(&scalar, &tensors, 8));
    tensors[2] = view(3, &[64, 192]);
    assert!(valid(&repeated, &tensors, 8));
    assert!(!valid(&scalar, &tensors, 8));
}
