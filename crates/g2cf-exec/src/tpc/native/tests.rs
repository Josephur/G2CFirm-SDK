// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::{
    arena::Arena,
    kernel::Kernel,
    tpc::{Cache, IndexSpace, KERNEL_BYTES, Tensor},
};
use Pointwise::*;

const ADD: Plan = Plan {
    kernel: Bf16Add,
    unroll: 8,
};

#[test]
fn every_image_has_a_unique_reviewed_pin_and_identical_logical_slots() {
    let mut pins = std::collections::BTreeSet::new();
    for kernel in [Bf16Copy, Bf16Add, Bf16AddMul, U32XorAdd] {
        let control = Plan { kernel, unroll: 1 }.emit().unwrap();
        let after_delay = |bytes: &[u8]| {
            let pc = bytes.chunks_exact(32).position(|w| w[0] == 0x88).unwrap();
            let pair = (pc + 2) * 32;
            <[u8; 32]>::try_from(&bytes[pair..pair + 32]).unwrap()
        };
        for unroll in [1, 2, 4, 8] {
            let p = Plan { kernel, unroll };
            let bytes = p.emit().unwrap();
            assert_eq!(kernel.identify(&bytes).unwrap(), p);
            assert_eq!(&bytes[..9 * 32], &control[..9 * 32]);
            assert_eq!(after_delay(&bytes), after_delay(&control));
            assert_eq!(
                &bytes[bytes.len() - 5 * 32..],
                &control[control.len() - 5 * 32..]
            );
            let auth = p.authenticate(Kernel::binary(&bytes).unwrap()).unwrap();
            assert!(pins.insert(auth.digest()));
            assert!(!auth.needs_h6() && !auth.small_vlm());
            let image = auth.image();
            assert_eq!(&image[..bytes.len()], bytes);
            assert!(image[bytes.len()..].iter().all(|&x| x == 0));
            let (code, r) = decode::check(p, &bytes).unwrap();
            assert!(r.paired_words > 0);
            assert_eq!(r.loop_bundles, code.body.len());
            assert!(r.vector_registers <= unroll + kernel.constants());
            if unroll == 8 {
                assert_eq!(r.loop_nops, 0);
            }
            let full = encode::emit(&code, Packing::Full).unwrap();
            assert_eq!(bytes.len() + r.paired_words * 32, full.len());
            assert_eq!(decode::check(p, &full).unwrap().0, code);
            assert!(p.verify(&full).is_err());
            assert!(p.authenticate(Kernel::binary(&full).unwrap()).is_err());
        }
    }
    assert_eq!(pins.len(), 16);
    assert_eq!(include_str!("manifest.sha384").lines().count(), pins.len());
}

#[test]
fn independently_assembled_fields_and_four_slot_issue() {
    // From isolated scalar, vector, load and store probes, in little-endian
    // u64 order. A loop target includes the solo word and the delay slot.
    let bytes = encode::emit(&schedule::lower(ADD).unwrap(), Packing::Full).unwrap();
    let word = |i: usize| -> [u64; 4] {
        std::array::from_fn(|j| {
            let off = 32 * i + 8 * j;
            u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
        })
    };
    assert_eq!(word(29), [0x42010188, 0x8000, 0x200000008, 0]);
    assert_eq!(word(30), [0x7e000000000fc, 0, 0xe0000000007c0000, 3]);
    assert_eq!(word(39), [0x1800420052617708, 0x818, 0x6030600000441a20, 9]);
    assert_eq!(word(48), [0x4000000000080, 0, 0xe0000000007c0000, 3]);
    let (code, r) = decode::check(ADD, &bytes).unwrap();
    assert_eq!(r.vector_registers, 7);
    assert_eq!(
        code.body[8],
        Bundle {
            load: Some(Load::Tensor(Row(6), Vrf(6))),
            scalar: Some(Scalar::Coordinate(Row(7))),
            vector: Some(Vector::Apply(Alu::AddBf16(Vrf(0)), Vrf(3))),
            store: Some(Store::Tensor(Row(1), Vrf(2))),
        }
    );
}

#[test]
fn malformed_streams_and_wrong_plans_are_rejected() {
    for unroll in [0, 3, 5, 7, 9, 16, u8::MAX] {
        assert!(Plan { unroll, ..ADD }.emit().is_err());
    }
    let p = Plan {
        kernel: Bf16AddMul,
        ..ADD
    };
    let mut bytes = p.emit().unwrap();
    for other in [
        ADD,
        Plan {
            kernel: U32XorAdd,
            ..p
        },
        Plan { unroll: 4, ..p },
    ] {
        assert!(other.authenticate(Kernel::binary(&bytes).unwrap()).is_err());
    }
    for n in 0..bytes.len() {
        assert!(p.verify(&bytes[..n]).is_err());
    }
    for bit in 0..bytes.len() * 8 {
        bytes[bit / 8] ^= 1 << (bit % 8);
        assert!(p.verify(&bytes).is_err(), "accepted flipped bit {bit}");
        bytes[bit / 8] ^= 1 << (bit % 8);
    }
    bytes.extend([0; 32]);
    assert!(p.verify(&bytes).is_err());
    assert!(p.verify(&[0; 2080]).is_err());
}

#[test]
fn decoder_rejects_valid_opcodes_with_invalid_dependencies() {
    let p = Plan {
        kernel: Bf16AddMul,
        unroll: 2,
    };
    let rejected = |mutate: fn(&mut [Bundle])| {
        let mut code = schedule::lower(p).unwrap();
        mutate(&mut code.body);
        let text = encode::emit(&code, Packing::Paired).unwrap();
        assert!(decode::check(p, &text).is_err());
    };
    let bad_setup = |mutate: fn(&mut [Bundle])| {
        let mut code = schedule::lower(p).unwrap();
        mutate(&mut code.setup[18..]);
        let text = encode::emit(&code, Packing::Paired).unwrap();
        assert!(decode::check(p, &text).is_err());
    };
    bad_setup(|b| b[0].vector = Some(Vector::Splat(0))); // scale clobbered
    bad_setup(|b| b[0].scalar = None); // no box end
    bad_setup(|b| b[1].scalar = Some(Scalar::ReadStart(0))); // clobber argument
    bad_setup(|b| b[2].load = None); // missing bias
    bad_setup(|b| b.swap(3, 4)); // I3 reused before end extraction
    bad_setup(|b| b.swap(3, 5)); // short SRF latency
    bad_setup(|b| b[4].load = Some(Load::Clear(Row(0)))); // duplicate clear
    rejected(|b| b[1].scalar = b[2].scalar.take()); // premature I2 reuse
    rejected(|b| b.swap(0, 1)); // address after load
    rejected(|b| b[3].load = Some(Load::Tensor(Row(1), Vrf(2)))); // overwrite
    rejected(|b| b.swap(4, 5)); // short load-to-ALU latency
    rejected(|b| b.swap(8, 9)); // short ALU-to-ALU latency
    rejected(|b| {
        b[9].store = b[10].store.take();
    }); // same-cycle store
    rejected(|b| b[10].store = Some(Store::Tensor(Row(1), Vrf(2)))); // wrong coordinate
    rejected(|b| b[9].vector = Some(Vector::Apply(Alu::Add32, Vrf(2))));
    rejected(|b| b[12].store = None);
    rejected(|b| b[4].scalar = Some(Scalar::Halt));
}

#[test]
fn launches_check_the_tail_box_pitch_and_scalars() {
    let mut arena = Arena::hbm(0x1001_6000_5000_0000, 1 << 20).unwrap();
    let code = arena.persistent(KERNEL_BYTES, KERNEL_BYTES).unwrap();
    let buffers = [(); 2].map(|_| arena.persistent(256 << 10, 128).unwrap());
    let launch = |p: Plan, rows: u32, width: u32, pitch: u32, args: &[u32], alias: bool| {
        let text = p.emit().unwrap();
        let k = p.authenticate(Kernel::binary(&text).unwrap()).unwrap();
        let lanes = if p.kernel == U32XorAdd { 64 } else { 128 };
        let mut tensors = buffers.map(|buffer| Tensor {
            buffer,
            size: [lanes, rows, 1, 1, 1],
            stride: [1, pitch, 0, 0, 0],
        });
        if alias {
            tensors[1] = tensors[0];
        }
        let space = IndexSpace {
            base: [0; 5],
            grid: [1, rows, 1, 1, 1],
            box_size: [1, width, 1, 1, 1],
            first_tpc: 0,
        };
        k.launch(
            &[arena.backing()],
            code,
            &tensors,
            args,
            space,
            Cache::Prefetch,
        )
    };
    let test = |n, w, s| launch(ADD, n, w, s, &[0x3f80], false).is_ok();
    assert!(test(512, 24, 192)); // last rank gets exactly eight rows
    assert!(!test(510, 24, 192));
    assert!(!test(512, 23, 192));
    assert!(!test(512, 16, 192)); // too many ranks
    assert!(!test(512, 24, 193));
    assert!(!test(512, 24, 64));
    assert!(!test(512, 24, 320)); // allocation too small
    assert!(launch(ADD, 8, 8, 128, &[0], true).is_err());
    let fused = Plan {
        kernel: Bf16AddMul,
        ..ADD
    };
    for args in [&[0][..], &[0, 0x7f80], &[0x10000, 0], &[0, 0xff81]] {
        assert!(launch(fused, 8, 8, 128, args, false).is_err());
    }
    assert!(launch(fused, 8, 8, 128, &[1, 0x8000], false).is_ok());
    let xor = Plan {
        kernel: U32XorAdd,
        unroll: 1,
    };
    assert!(launch(xor, 1, 1, 0, &[u32::MAX, 0x7f80], false).is_ok());
    assert!(launch(xor, 2, 1, 96, &[0, 1], false).is_ok());
    assert!(launch(xor, 2, 1, 95, &[0, 1], false).is_err());
}

#[test]
fn single_add_matches_the_existing_pin_and_entry_is_mandatory() {
    let plan = Plan { unroll: 1, ..ADD };
    let text = plan.emit().unwrap();
    assert_eq!(
        plan.authenticate(Kernel::binary(&text).unwrap())
            .unwrap()
            .digest(),
        crate::tpc::BF16_ADD.text_sha384
    );
    assert!(plan.verify(&text[9 * 32..]).is_err());
    for i in [0, 1, 2, 6, 13] {
        let mut code = schedule::lower(ADD).unwrap();
        code.setup[i] = Bundle::default();
        assert!(decode::check(ADD, &encode::emit(&code, Packing::Paired).unwrap()).is_err());
    }
    let mut code = schedule::lower(ADD).unwrap();
    code.setup[7].store = Some(Store::Config(1));
    assert!(decode::check(ADD, &encode::emit(&code, Packing::Paired).unwrap()).is_err());
}

#[test]
fn independently_supplied_hash_cannot_readmit_a_stalled_image() {
    let p = Plan { unroll: 1, ..ADD };
    let expanded = encode::emit(&schedule::lower(p).unwrap(), Packing::Full).unwrap();
    let mut custom = crate::tpc::BF16_ADD;
    custom.text_sha384 = sha384(&expanded);
    assert_eq!(custom.text_sha384, STALLED[1]);
    assert!(
        custom
            .authenticate(Kernel::binary(&expanded).unwrap())
            .is_err()
    );
    assert!(Bf16Add.identify(&expanded).is_err());
    let mut padded = expanded;
    for size in [padded.len() + 32, KERNEL_BYTES as usize] {
        padded.resize(size, 0);
        custom.text_sha384 = sha384(&padded);
        assert!(known_stall(&padded, &custom.text_sha384));
        assert!(
            custom
                .authenticate(Kernel::binary(&padded).unwrap())
                .is_err()
        );
    }
    assert!(Bf16AddMul.identify(&p.emit().unwrap()).is_err());
}
