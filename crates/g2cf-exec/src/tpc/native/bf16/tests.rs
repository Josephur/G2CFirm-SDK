// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::{
    arena::Arena,
    tpc::{Cache, IndexSpace, KERNEL_BYTES, Tensor},
};
use Operation::*;
use isa::{Inst::*, Math::*};

const SUM: Plan = Plan {
    kernel: Sum,
    lanes: 2048,
    unroll: 8,
};
const NORM: Plan = Plan {
    kernel: RmsNorm,
    lanes: 2048,
    unroll: 1,
};
const GATED: Plan = Plan {
    kernel: SiluMul,
    lanes: 128,
    unroll: 4,
};

#[test]
fn interleaved_gate_preserves_the_four_row_dataflow_and_pin_separation() {
    let image = Image::InterleavedSiluMul4;
    assert_eq!(image.plan(), GATED);
    let original = GATED.emit().unwrap();
    let text = image.emit().unwrap();
    let info = image.verify(&text).unwrap();
    assert_eq!((info.loop_bundles, info.text_bytes), (96, 3040));
    assert_eq!((info.paired_words, info.vector_registers), (41, 40));
    assert_eq!(GATED.verify(&original).unwrap().loop_bundles, 98);
    assert!(SiluMul.identify(&text).is_err());
    assert!(GATED.authenticate(Kernel::binary(&text).unwrap()).is_err());
    assert!(
        image
            .authenticate(Kernel::binary(&original).unwrap())
            .is_err()
    );
    let auth = image.authenticate(Kernel::binary(&text).unwrap()).unwrap();
    assert!(auth.needs_h6() && auth.small_vlm());
    assert_eq!(auth.digest(), image.pin().unwrap());
    let mut padded = text.clone();
    padded.extend([0; 32]);
    assert!(image.verify(&padded).is_err());

    let base = lower::build(Image::Standard(GATED)).unwrap();
    let new = lower::build(image).unwrap();
    assert_eq!(base.range, new.range);
    assert_eq!(base.constants, new.constants);
    assert_eq!(base.body[..2], new.body[..2]);

    // Match every instruction and the last writer of each source and
    // destination. This includes the implicit accumulator and LUT clears.
    let flow = |code: &lower::Code| {
        let mut writer = [None; 48];
        let mut edges = Vec::new();
        for &op in code.body.iter().flatten().flatten() {
            let (read, write, _) = op.effects();
            let sources: Vec<_> = schedule::registers(read | write)
                .map(|i| writer[i])
                .collect();
            edges.push((op, sources));
            for i in schedule::registers(write) {
                writer[i] = Some(op);
            }
        }
        edges
    };
    let mut expected = flow(&base);
    for edge in flow(&new) {
        let i = expected.iter().position(|e| *e == edge).unwrap();
        expected.swap_remove(i);
    }
    assert!(expected.is_empty());

    let at = |op| new.body.iter().position(|b| b.contains(&Some(op))).unwrap();
    for r in 0..4 {
        let x = r * 8;
        let y = x + 7;
        let first = at(Alu(y, Mul16(x, x + 4)));
        let gate = at(Alu(y, Mul16(y, 35 + r)));
        assert_eq!(gate - first, 6);
        assert_eq!(at(Store(r, 2, y)), gate + 1);
        for (slot, dest) in [(0, x), (1, 35 + r)] {
            assert!((1..=8).contains(&at(Load(r, slot, dest))));
        }
    }
    assert!(at(Alu(7, Mul16(7, 35))) < at(Alu(31, Mul16(24, 28))));
    assert!(
        new.body[at(Store(0, 2, 7))..]
            .iter()
            .all(|b| b[0].is_none())
    );
}

#[test]
fn interleaved_checks_reject_overlapping_io_and_early_gate_before_pinning() {
    // Keep all coordinates and register assignments intact. Even a gate
    // load with ample time before its use cannot share the first store.
    let mut code = lower::build(Image::InterleavedSiluMul4).unwrap();
    assert_eq!(code.body[8][0], Some(Load(3, 1, 38)));
    assert_eq!(code.body[88][3], Some(Store(0, 2, 7)));
    code.body[88][0] = code.body[8][0].take();
    let text = code.encode(GATED).unwrap();
    assert!(verify::check(GATED, &code, &text).is_err());

    // A free vector slot one issue earlier would leave only five issues
    // between the last row's SiLU product and its dependent multiply.
    let mut code = lower::build(Image::InterleavedSiluMul4).unwrap();
    assert_eq!(code.body[88][2], Some(Alu(31, Mul16(24, 28))));
    assert_eq!(code.body[93][2], None);
    assert_eq!(code.body[94][2], Some(Alu(31, Mul16(31, 38))));
    code.body[93][2] = code.body[94][2].take();
    let text = code.encode(GATED).unwrap();
    assert!(verify::check(GATED, &code, &text).is_err());
}

#[test]
fn phased_images_have_unique_pins_and_an_explicit_eight_row_contract() {
    let mut pins = std::collections::BTreeSet::new();
    for p in Plan::supported() {
        assert!(pins.insert(p.pin().unwrap()));
    }
    assert!(pins.insert(Image::InterleavedSiluMul4.pin().unwrap()));
    for (image, op, bytes, paired, issues, idle, regs) in [
        (Image::PhasedSilu8, Silu, 5536, 75, 204, 26, 32),
        (Image::PhasedSiluMul8, SiluMul, 5856, 86, 225, 32, 40),
    ] {
        let plan = image.plan();
        assert_eq!(
            plan,
            Plan {
                kernel: op,
                lanes: 128,
                unroll: 8
            }
        );
        let text = image.emit().unwrap();
        let info = image.verify(&text).unwrap();
        assert_eq!((info.text_bytes, info.paired_words), (bytes, paired));
        assert_eq!((info.loop_bundles, info.loop_nops), (issues, idle));
        assert_eq!(info.vector_registers, regs);
        assert!(op.identify(&text).is_err());
        assert!(plan.emit().is_err());
        assert!(plan.verify(&text).is_err());
        let auth = image.authenticate(Kernel::binary(&text).unwrap()).unwrap();
        assert!(auth.needs_h6() && auth.small_vlm());
        assert!(pins.insert(auth.digest()));
        assert!(!super::super::excluded(&text, &auth.digest()));
        let mut damaged = text;
        damaged[256] ^= 0x10;
        assert!(image.verify(&damaged).is_err());
    }
    assert_eq!(pins.len(), 44);
    assert_eq!(include_str!("phased.sha384").lines().count(), 2);
}

#[test]
#[ignore = "exhaustive offline qualification, run in release mode"]
fn single_bit_pre_pin_phased() {
    let mut attempts = 0;
    for image in [Image::PhasedSilu8, Image::PhasedSiluMul8] {
        attempts += verify::mutations::sweep(
            &format!("{image:?}"),
            lower::build(image).unwrap(),
            image.emit().unwrap(),
            |code, text| verify::check(image.plan(), code, text),
        );
    }
    assert_eq!(attempts, 80_128);
}

#[test]
fn phased_reads_require_one_initialized_coordinate_and_input_per_row() {
    for (image, gated) in [(Image::PhasedSilu8, false), (Image::PhasedSiluMul8, true)] {
        let reject = |old, new, swap| {
            let mut code = lower::build(image).unwrap();
            let mut changed = 0;
            for op in code.body.iter_mut().flatten() {
                if *op == Some(old) {
                    *op = new;
                    changed += 1;
                } else if swap && *op == new {
                    *op = Some(old);
                    changed += 1;
                }
            }
            assert_eq!(changed, 1 + usize::from(swap));
            assert!(phased::check(&code.constants, &code.body, gated).is_err());
            let text = code.encode(image.plan()).unwrap();
            assert!(verify::check(image.plan(), &code, &text).is_err());
        };
        reject(Load(7, 0, 7), None, false);
        reject(Load(7, 0, 7), Some(Load(0, 0, 0)), false);
        reject(Offset(7), Some(Offset(1)), false);
        reject(Load(0, 0, 0), Some(Counter(0)), false);
        // Keep every expected load, but read row seven before its offset.
        reject(Load(0, 0, 0), Some(Load(7, 0, 7)), true);
        if gated {
            reject(Load(7, 1, 15), None, false);
            reject(Load(7, 1, 15), Some(Load(0, 1, 8)), false);
            reject(Load(7, 1, 15), Some(Load(7, 0, 7)), false);
        }
    }
}

#[test]
fn phased_proof_rejects_wrong_rows_and_short_phase_boundaries_before_pinning() {
    let image = Image::PhasedSiluMul8;
    let reject = |modify: fn(&mut lower::Code)| {
        let mut code = lower::build(image).unwrap();
        modify(&mut code);
        assert!(phased::check(&code.constants, &code.body, true).is_err());
        let text = code.encode(image.plan()).unwrap();
        assert!(verify::check(image.plan(), &code, &text).is_err());
    };
    // A ready, initialized reciprocal from the wrong row is hazard-free.
    // A register-readiness check alone would miss this corruption.
    reject(|code| {
        let mul = code
            .body
            .iter_mut()
            .flatten()
            .find(|op| **op == Some(Alu(3, Mul16(3, 23))))
            .unwrap();
        *mul = Some(Alu(3, Mul16(3, 20)));
    });
    reject(|code| {
        let gate = code
            .body
            .iter_mut()
            .flatten()
            .find(|op| **op == Some(Alu(4, Mul16(4, 12))))
            .unwrap();
        *gate = Some(Alu(4, Mul16(4, 8)));
    });
    reject(|code| {
        let store = code
            .body
            .iter_mut()
            .flatten()
            .find(|op| **op == Some(Store(7, 2, 7)))
            .unwrap();
        *store = Some(Store(7, 2, 3));
    });
    reject(|code| {
        let gap = code
            .body
            .iter()
            .rposition(|slot| matches!(slot[0], Some(Load(..))))
            .unwrap()
            + 1;
        assert_eq!(code.body.remove(gap), [None; 4]);
    });
}

#[test]
fn pins_are_unique_and_lookup_classification_matches_every_plan() {
    let mut pins = std::collections::BTreeSet::new();
    for p in Plan::supported() {
        let text = p.emit().unwrap();
        let info = p.verify(&text).unwrap();
        assert!(info.paired_words > 0 && info.vector_registers <= 40);
        assert_eq!(text.len(), info.text_bytes);
        assert_eq!(p.kernel.identify(&text).unwrap(), p);
        let auth = p.authenticate(Kernel::binary(&text).unwrap()).unwrap();
        assert!(pins.insert(auth.digest()));
        assert_eq!(auth.digest(), sha384(&text));
        assert_eq!(auth.needs_h6(), p.needs_h6());
        assert_eq!(auth.small_vlm(), p.needs_h6());
        if p.unroll == 8 && !p.needs_h6() {
            assert_eq!(info.loop_nops, 0);
        }
    }
    assert_eq!(pins.len(), 41);
    assert_eq!(pins.len(), include_str!("manifest.sha384").lines().count());
}

#[test]
fn rejects_unsupported_extents_wrong_kernels_and_corrupt_control_flow() {
    for bad in [
        Plan {
            kernel: Silu,
            unroll: 8,
            ..GATED
        },
        Plan {
            kernel: SiluMul,
            unroll: 8,
            ..GATED
        },
        Plan { lanes: 0, ..SUM },
        Plan { lanes: 384, ..SUM },
        Plan {
            lanes: 4096,
            ..NORM
        },
        Plan {
            lanes: 256,
            ..GATED
        },
        Plan { unroll: 0, ..NORM },
        Plan { unroll: 2, ..NORM },
        Plan { unroll: 2, ..SUM },
        Plan { unroll: 3, ..GATED },
        Plan {
            unroll: u8::MAX,
            ..SUM
        },
    ] {
        assert!(bad.emit().is_err());
    }
    for (p, other) in [(SUM, SumSquares), (NORM, Sum), (GATED, Silu)] {
        let code = lower::build(Image::Standard(p)).unwrap();
        let mut text = p.emit().unwrap();
        assert!(other.identify(&text).is_err());
        assert!(
            Plan { kernel: other, ..p }
                .authenticate(Kernel::binary(&text).unwrap())
                .is_err()
        );
        for n in [0, 32, 128, text.len() - 32, text.len() - 1] {
            assert!(p.verify(&text[..n]).is_err());
        }
        let pc = text.chunks_exact(32).position(|w| w[0] == 0x88).unwrap();
        for at in [
            0,
            3,
            pc,
            pc + 1,
            pc + 2,
            text.len() / 32 - 5,
            text.len() / 32 - 1,
        ] {
            for byte in [0, 1, 4, 11, 15, 16, 23, 30, 31] {
                let i = 32 * at + byte;
                text[i] ^= 0x80;
                assert!(verify::check(p, &code, &text).is_err(), "{p:?} byte {i}");
                text[i] ^= 0x80;
            }
        }
        text.extend([0; 32]);
        assert!(p.verify(&text).is_err());
    }
}

#[test]
fn coverage_and_hazards_reject_bad_schedules_before_pinning() {
    let reject = |p, change: fn(&mut lower::Code)| {
        let mut code = lower::build(Image::Standard(p)).unwrap();
        change(&mut code);
        let text = code.encode(p).unwrap();
        assert!(verify::check(p, &code, &text).is_err());
    };
    reject(SUM, |code| {
        // Column 128 is now loaded twice, column 256 never.
        let column = code
            .body
            .iter_mut()
            .flatten()
            .find(|op| **op == Some(Column(2, 256)))
            .unwrap();
        *column = Some(Column(2, 128));
    });
    reject(SUM, |code| {
        // Illegal clobber of a fixed shuffle mask.
        let zero = code
            .body
            .iter_mut()
            .flatten()
            .find(|op| **op == Some(Alu(0, Zero)))
            .unwrap();
        *zero = Some(Alu(16, Zero));
    });
    reject(NORM, |code| {
        let store = code
            .body
            .iter_mut()
            .flatten()
            .find(|op| matches!(op, Some(Store(..))))
            .unwrap();
        *store = None;
    });
    reject(NORM, |code| {
        let first = code
            .body
            .iter_mut()
            .flatten()
            .find(|op| **op == Some(Alu(12, Widen(24))))
            .unwrap();
        *first = Some(Alu(12, Widen(23))); // no value on loop entry
    });
    reject(GATED, |code| {
        let last = code
            .body
            .iter()
            .position(|s| s[2] == Some(Alu(7, Mul16(7, 35))))
            .unwrap();
        let first = code
            .body
            .iter()
            .position(|s| s[2] == Some(Alu(7, Mul16(0, 4))))
            .unwrap();
        code.body[last][2] = None;
        code.body[first + 4][2] = Some(Alu(7, Mul16(7, 35))); // needs six cycles
    });
}

#[test]
fn validates_shapes_aliases_tails_and_epsilon_before_launch() {
    let mut arena = Arena::hbm(0x1001_6000_5000_0000, 4 << 20).unwrap();
    let code = arena.persistent(KERNEL_BYTES, KERNEL_BYTES).unwrap();
    let buffers = [(); 3].map(|_| arena.persistent(1 << 20, 128).unwrap());
    for image in [
        Image::Standard(SUM),
        Image::Standard(NORM),
        Image::Standard(GATED),
        Image::InterleavedSiluMul4,
        Image::PhasedSilu8,
        Image::PhasedSiluMul8,
        Image::Standard(Plan {
            kernel: Silu,
            ..GATED
        }),
    ] {
        let plan = image.plan();
        let text = image.emit().unwrap();
        let auth = image.authenticate(Kernel::binary(&text).unwrap()).unwrap();
        let args: &[_] = if plan == NORM {
            &[1.0e-5f32.to_bits()]
        } else {
            &[]
        };
        let space = IndexSpace {
            base: [0; 5],
            grid: [1, 56, 1, 1, 1],
            box_size: [1, 24, 1, 1, 1],
            first_tpc: 7,
        };
        let len = if matches!(plan.kernel, RmsNorm | SiluMul) {
            3
        } else {
            2
        };
        let t: Vec<_> = buffers[..len]
            .iter()
            .enumerate()
            .map(|(i, &b)| {
                let size = if !plan.needs_h6() && i == 1 {
                    64
                } else {
                    plan.lanes
                };
                let mut t = Tensor::dense(b, &[size, 56]).unwrap();
                t.stride[1] += 64;
                t
            })
            .collect();
        let owned = [arena.backing()];
        let bind =
            |t: &[Tensor], args: &[u32], s| auth.bind(&owned, code, t, args, s, Cache::Prefetch);
        assert!(bind(&t, args, space).is_ok());
        let raw = auth.launch(&owned, code, &t, args, space, Cache::Resident);
        if plan.needs_h6() {
            assert!(matches!(raw, Err(Error::Sync)));
        } else {
            assert!(raw.is_ok());
        }
        assert!(bind(&t[..1], args, space).is_err());
        assert!(bind(&t, &[0], space).is_err());
        if plan == NORM {
            for eps in [-0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                assert!(bind(&t, &[eps.to_bits()], space).is_err());
            }
            assert!(bind(&t, &[], space).is_err());
        }
        let mut bad = space;
        bad.base[1] = 1;
        assert!(bind(&t, args, bad).is_err());
        if plan.unroll > 1 {
            bad = space;
            bad.box_size[1] = 23;
            assert!(bind(&t, args, bad).is_err());
            bad = space;
            bad.grid[1] = 55;
            let mut short = t.clone();
            short.iter_mut().for_each(|v| v.size[1] = 55);
            assert!(bind(&short, args, bad).is_err());
            if plan.unroll == 8 {
                // A valid four-row box and tail would strand half an
                // iteration under either eight-row activation image.
                bad = space;
                bad.box_size[1] = 20;
                assert!(bind(&t, args, bad).is_err());
                bad = space;
                bad.grid[1] = 52;
                short.iter_mut().for_each(|v| v.size[1] = 52);
                assert!(bind(&short, args, bad).is_err());
            }
        }
        for i in 0..len {
            let mut bad = t.clone();
            bad[i].stride[1] += 1;
            assert!(bind(&bad, args, space).is_err());
            bad[i] = t[i];
            bad[i].size[0] -= 1;
            assert!(bind(&bad, args, space).is_err());
            bad[i] = t[i];
            bad[i].buffer = buffers[i].subspan(0, 128).unwrap();
            assert!(bind(&bad, args, space).is_err());
        }
        let mut alias = t.clone();
        alias[len - 1].buffer = buffers[0];
        assert!(bind(&alias, args, space).is_err());
    }
}

#[test]
fn retired_activations_stay_out_of_native_and_custom_pins() {
    // Independent SHA-384 observations for the two retired pairs. Never
    // regenerate them. The ordinary exclusion gate strips zero padding.
    for digest in [
        "635be43ab79c1d13ca92c702076f0891617561a5c20d1403b74edb152376fe06903b5d3e91230feec092601ea9ce5248",
        "6c928c2fa3022bf183d20bb0a07f7edfb238f1a8d4e81ae3f18b6780682c7a725713944e5696e9d3fc6ac63929fc1c4d",
        "db2e95d9cc3e5ce59ede510f00911d2b0a7f3f9b7bb7271a4cce04ddf287c4ff3e24376e952938ae1330f855abdfcbf8",
        "c1d5188cd03d5afc035a1d404fe67e945b2e292e03249161ef4d1f73f623dd77db1c5ccb604b84fff1408413088dcc78",
    ] {
        let hash =
            std::array::from_fn(|i| u8::from_str_radix(&digest[2 * i..2 * i + 2], 16).unwrap());
        assert!(super::super::excluded(&[], &hash));
        assert!(!include_str!("manifest.sha384").contains(digest));
        assert!(!include_str!("interleaved.sha384").contains(digest));
        assert!(!include_str!("phased.sha384").contains(digest));
    }
    for op in [Silu, SiluMul] {
        let wide = Plan {
            kernel: op,
            lanes: 128,
            unroll: 8,
        };
        assert!(wide.emit().is_err());
        assert!(Image::Standard(wide).spec().is_err());
        assert!(wide.pin().is_err());
    }
}
