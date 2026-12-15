// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::{
    arena::{SRAM_BYTES, Span},
    kernel::Kernel,
    packets::PacketError as Error,
};

const TEXT: [u8; 32] = [0; 32]; // offline stand-in, never a live pin
const SPACE: IndexSpace = IndexSpace {
    base: [0; 5],
    grid: [1, 376, 1, 1, 1],
    box_size: [1, 16, 1, 1, 1],
    first_tpc: 0,
};
const BIAS: u32 = 0x4000;

fn addon() -> Authenticated<'static> {
    let mut spec = BF16_ADD;
    spec.text_sha384 = sha384(&TEXT);
    spec.authenticate(Kernel::binary(&TEXT).unwrap()).unwrap()
}

fn allocations() -> ([Span; 2], Span, [Tensor; 2]) {
    let mut h = Arena::hbm(0x1001_6000_5000_0000, 1 << 20).unwrap();
    let mut s = Arena::sram(SRAM_BYTES).unwrap();
    let code = h.persistent(KERNEL_BYTES, KERNEL_BYTES).unwrap();
    let take = |a: &mut Arena| {
        Tensor::dense(a.persistent(128 * 376 * 2, 128).unwrap(), &[128, 376]).unwrap()
    };
    let tensors = [take(&mut h), take(&mut s)];
    ([h.backing(), s.backing()], code, tensors)
}

#[test]
fn pin_and_contract_precede_any_code_or_argument_emission() {
    let file = Kernel::binary(&TEXT).unwrap();
    assert!(BF16_ADD.authenticate(file).is_err());
    assert!(kernel_image(&TEXT).is_err());
    let mut bad = TEXT;
    bad[31] ^= 1;
    let mut spec = BF16_ADD;
    spec.text_sha384 = sha384(&TEXT);
    assert!(spec.authenticate(Kernel::binary(&bad).unwrap()).is_err());
    let image = addon().image();
    assert_eq!(image.len(), KERNEL_BYTES as usize);
    assert_eq!(&image[..32], &TEXT);
    assert!(image[32..].iter().all(|&x| x == 0));
    let (owned, code, views) = allocations();
    let kernel = addon();
    let make = |args: &[Tensor], words: &[u32], space| {
        kernel.launch(&owned, code, args, words, space, Cache::Prefetch)
    };
    for invalid in [&[][..], &[BIAS, 0], &[0x1_4000], &[0x7fc1], &[0xff80]] {
        assert!(make(&views, invalid, SPACE).is_err());
    }
    assert!(make(&views[..1], &[BIAS], SPACE).is_err());
    assert!(make(&[views[0], views[0]], &[BIAS], SPACE).is_err());
    let mut wrong = views;
    wrong[1].size[0] = 127;
    assert!(make(&wrong, &[BIAS], SPACE).is_err());
    let mut space = SPACE;
    space.grid[1] -= 1;
    assert!(make(&views, &[BIAS], space).is_err());
    for (reg, value) in [(0, 1), (1, u32::MAX)] {
        let mut space = SPACE;
        space.base[reg] = value;
        assert!(make(&views, &[BIAS], space).is_err());
    }
}

#[test]
fn instruction_fetch_width_follows_authenticated_text_only() {
    let (owned, code, views) = allocations();
    for len in [32, 32768, 32800, 65536] {
        // Zero tails count toward authenticated length. Trimming them
        // would silently turn the 32,800-byte case into a half fetch.
        let text = vec![0; len];
        let mut spec = BF16_ADD;
        spec.text_sha384 = sha384(&text);
        let kernel = spec.authenticate(Kernel::binary(&text).unwrap()).unwrap();
        let launch = |k: &Authenticated<'_>, cache| {
            k.launch(&owned, code, &views, &[BIAS], SPACE, cache)
                .unwrap()
        };
        let cold = launch(&kernel, Cache::Prefetch);
        let warm = launch(&kernel, Cache::Resident);
        let image = kernel.image();
        let full = kernel.with_full_prefetch();
        let control = launch(&full, Cache::Prefetch);
        assert_eq!(image.len(), 65536);
        assert_eq!(image, full.image());
        assert_eq!(warm.program(), launch(&full, Cache::Resident).program());
        assert_eq!(cold.context(), control.context());
        assert_eq!(control.program()[30..32], [16, 0x21bd_9400]);
        let mut expected = control.program().to_vec();
        if len <= 32768 {
            expected[30] = 32;
        }
        assert_eq!(cold.program(), expected);
    }
}

#[test]
fn partial_box_and_scalar_fields_are_exact() {
    let (owned, code, views) = allocations();
    let kernel = addon();
    let cold = kernel
        .launch(&owned, code, &views, &[BIAS], SPACE, Cache::Prefetch)
        .unwrap();
    let warm = kernel
        .launch(&owned, code, &views, &[BIAS], SPACE, Cache::Resident)
        .unwrap();
    let wd = warm.context();
    assert_eq!(wd, cold.context());
    assert_eq!(wd[6], 23 * wd[11] + 8);
    assert_eq!(wd[15..18], [0x100, 32 << 16, 0]);
    assert_eq!(cold.program().len(), 102);
    assert_eq!(warm.program().len(), 66);
    assert_eq!(cold.program()[36..], *warm.program());
    assert_eq!(
        warm.program()[..8],
        [
            0x1001_6000,
            0x81bae800,
            0x5000_0000,
            0x81bae400,
            0x1001_6000,
            0x81b5e000,
            0x5001_0000,
            0x81b5dc00
        ]
    );
    let w = warm.program();
    assert_eq!(
        &w[w.len() - 10..],
        &[
            0x80000001, 0x81badc00, 0x01062006, 0x81bb1400, 0, 0x81bb1800, BIAS, 0x81bb2000, 0,
            0xc1bba000
        ]
    );
    assert_eq!(&w[12..23], &[0x11f06, 128, 1, 376, 128, 1, 0, 1, 0, 1, 0]);
}

#[test]
fn every_launch_rewrites_both_halves_before_any_tensor_fields() {
    let (owned, code, [hbm, sram]) = allocations();
    let kernel = addon();
    for args in [[hbm, sram], [sram, hbm], [hbm, sram]] {
        let launch = kernel
            .launch(&owned, code, &args, &[BIAS], SPACE, Cache::Resident)
            .unwrap();
        let words = launch.program();
        for (offset, reg, span) in [
            (0, 0xbae4, code),
            (4, 0xb5dc, args[0].buffer),
            (30, 0xb62c, args[1].buffer),
        ] {
            assert_eq!(
                words[offset..offset + 4],
                [
                    (span.address() >> 32) as u32,
                    0x8100_0000 | ((reg + 4) << 8),
                    span.address() as u32,
                    0x8100_0000 | (reg << 8)
                ]
            );
        }
    }
}

#[test]
fn bad_apertures_capacity_overlap_or_ownership_fail_closed() {
    let (owned, code, views) = allocations();
    let kernel = addon();
    let make = |pools: &[Span], image, args: &[Tensor]| {
        kernel.launch(pools, image, args, &[BIAS], SPACE, Cache::Resident)
    };
    for wrong in [
        code.subspan(0, KERNEL_BYTES - 1).unwrap(),
        owned[0].subspan(128, KERNEL_BYTES).unwrap(),
        owned[1].subspan(0, KERNEL_BYTES).unwrap(),
        owned[0].subspan(KERNEL_BYTES, KERNEL_BYTES).unwrap(),
    ] {
        assert!(make(&owned, wrong, &views).is_err());
    }
    assert!(make(&owned[..1], code, &views).is_err());
    assert!(make(&owned[1..], code, &views).is_err());
    assert!(make(&[owned[0], owned[1], code], code, &views).is_err());
    assert!(make(&[code, views[1].buffer], code, &views).is_err());
    let mut wrong = views;
    for span in [
        views[0]
            .buffer
            .subspan(0, views[0].buffer.bytes() - 1)
            .unwrap(),
        owned[0]
            .subspan(KERNEL_BYTES + 2, views[0].buffer.bytes())
            .unwrap(),
        owned[1].subspan(128, views[0].buffer.bytes()).unwrap(),
        owned[0]
            .subspan(KERNEL_BYTES - 128, views[0].buffer.bytes())
            .unwrap(),
    ] {
        wrong[0].buffer = span;
        assert!(make(&owned, code, &wrong).is_err());
    }
    assert!(make(&[code, views[0].buffer, views[1].buffer], code, &views).is_ok());
}

fn contract(operands: &[Operand], scalar_words: usize) -> KernelSpec<'_> {
    KernelSpec {
        text_sha384: sha384(&TEXT),
        operands,
        scalar_words,
        validate: |_, _, _| Ok(()),
    }
}

#[test]
fn independent_kernel_arity_and_register_limits() {
    let (owned, code, [src, dst]) = allocations();
    let data = || Kernel::binary(&TEXT).unwrap();
    let mut slots = [Operand::Input(Element::Bf16); 16];
    slots[15] = Operand::Output(Element::Bf16);
    let mut tensors = [src; 16];
    tensors[15] = dst;
    let scalars: [u32; 32] = std::array::from_fn(|i| 99 + i as u32);
    let kernel = contract(&slots, 32).authenticate(data()).unwrap();
    let launch = kernel
        .launch(&owned, code, &tensors, &scalars, SPACE, Cache::Prefetch)
        .unwrap();
    let program = launch.program();
    assert_eq!(program[36 + 4 + 15 * 26 + 1], 0x81ba9000);
    assert!(program.windows(4).any(|words| words
        == [
            (dst.buffer.address() >> 32) as u32,
            0x81ba9000,
            dst.buffer.address() as u32,
            0x81ba8c00
        ]));
    assert_eq!(
        &program[program.len() - 4..],
        &[130, 0x81bb9c00, 0, 0xc1bba000]
    );
    assert!(crate::packets::tpc_ecb(std::mem::size_of_val(program) as u32).is_ok());
    for bad in [
        contract(&[], 1),
        contract(&[Operand::Input(Element::I8); 17], 1),
        contract(&slots, 33),
    ] {
        assert!(bad.authenticate(data()).is_err());
    }
    let bytes = [1; 4];
    let mut short = contract(&slots, 0);
    short.text_sha384 = sha384(&bytes);
    assert!(short.authenticate(Kernel::binary(&bytes).unwrap()).is_err());
}

#[test]
fn pitched_views_use_the_final_element_and_must_fit_irf32() {
    let (owned, code, [src, dst]) = allocations();
    let operands = [Operand::Input(Element::I8), Operand::Output(Element::F32)];
    let kernel = contract(&operands, 0)
        .authenticate(Kernel::binary(&TEXT).unwrap())
        .unwrap();
    let pitched = Tensor {
        buffer: dst.buffer.subspan(0, 4 * (128 + 2 * 192 + 640)).unwrap(),
        size: [128, 3, 1, 1, 2],
        stride: [1, 192, 0, 0, 640],
    };
    let make = |view| kernel.launch(&owned, code, &[src, view], &[], SPACE, Cache::Resident);
    let launch = make(pitched).unwrap();
    assert_eq!(launch.views[0].span.bytes(), 128 * 376);
    assert_eq!(launch.views[1].span, pitched.buffer);
    assert_eq!(launch.program()[38], 0x41f07); // last active axis 4, F32
    let mut bad = pitched;
    bad.buffer = pitched
        .buffer
        .subspan(0, pitched.buffer.bytes() - 1)
        .unwrap();
    assert!(matches!(make(bad), Err(Error::Address)));
    for stride in [
        [0, 192, 0, 0, 640],
        [1, 127, 0, 0, 640],
        [1, 192, 0, 0, 511],
        [1, 192, 1, 0, 640],
        [1, 192, 0, 0, i32::MAX as u32],
        [1, 192, 0, 0, u32::MAX],
    ] {
        assert!(make(Tensor { stride, ..pitched }).is_err());
    }
    for dims in [
        &[][..],
        &[1, 2, 3, 4, 5, 6],
        &[128, 0],
        &[u32::MAX, u32::MAX],
    ] {
        assert!(Tensor::dense(dst.buffer, dims).is_err());
    }
    let mut bad = pitched;
    bad.size[2] = 0;
    assert!(make(bad).is_err());
}

#[test]
fn work_distribution_checks_every_axis_and_total_boxes() {
    let (owned, code, views) = allocations();
    let kernel = contract(BF16_ADD.operands, 0)
        .authenticate(Kernel::binary(&TEXT).unwrap())
        .unwrap();
    let submit = |space| kernel.launch(&owned, code, &views, &[], space, Cache::Resident);
    let space = IndexSpace {
        base: [1, 2, 3, 4, 5],
        grid: [4, 6, 1, 1, 1],
        box_size: [1; 5],
        first_tpc: 23,
    };
    let good = submit(space).unwrap();
    assert_eq!(good.context()[..5], space.base);
    assert_eq!(good.context()[15], 0x117);
    for invalid in [
        IndexSpace {
            first_tpc: 24,
            ..space
        },
        IndexSpace {
            grid: [5, 5, 1, 1, 1],
            ..space
        },
        IndexSpace {
            grid: [1, 1, 1, 1, 0],
            ..space
        },
        IndexSpace {
            box_size: [1, 1, 0, 1, 1],
            ..space
        },
        IndexSpace {
            box_size: [1, 1, 1, 2, 1],
            ..space
        },
        IndexSpace {
            base: [0, 0, 0, 0, i32::MAX as u32],
            ..space
        },
        IndexSpace {
            grid: [1, u32::MAX, 1, 1, 1],
            ..space
        },
        IndexSpace {
            base: [i32::MAX as u32 - 4, 0, 0, 0, 0],
            box_size: [3, 1, 1, 1, 1],
            ..space
        },
    ] {
        assert!(submit(invalid).is_err());
    }
}

#[test]
fn pair_contract_checks_shapes_bias_and_grid() {
    let mut spec = BF16_PAIR;
    spec.text_sha384 = sha384(&TEXT);
    let kernel = spec.authenticate(Kernel::binary(&TEXT).unwrap()).unwrap();
    let mut s = Arena::sram(SRAM_BYTES).unwrap();
    let mut h = Arena::hbm(0x1001_6000_5000_0000, 1 << 20).unwrap();
    let code = h.persistent(KERNEL_BYTES, KERNEL_BYTES).unwrap();
    let src = s.persistent(8 * 1024 * 2, 128).unwrap();
    let dst = s.persistent(8 * 512 * 2, 128).unwrap();
    let owned = [h.backing(), s.backing()];
    let tensors = [
        Tensor::dense(src, &[128, 4, 2, 8]).unwrap(),
        Tensor::dense(dst, &[128, 4, 8]).unwrap(),
    ];
    let space = IndexSpace {
        base: [0; 5],
        grid: [1, 4, 8, 1, 1],
        box_size: [1, 2, 1, 1, 1],
        first_tpc: 0,
    };
    assert!(
        kernel
            .launch(&owned, code, &tensors, &[0x40e0], space, Cache::Prefetch)
            .is_ok()
    );
    // Reject nonfinite bias, upper bits, wrong grid, nonzero base, mismatched shape.
    for bad_bias in [0x1_4000, 0x7f80, 0x7fc1, 0xff80] {
        assert!(
            kernel
                .launch(&owned, code, &tensors, &[bad_bias], space, Cache::Prefetch)
                .is_err()
        );
    }
    assert!(
        kernel
            .launch(&owned, code, &tensors, &[], space, Cache::Prefetch)
            .is_err()
    );
    for bad_space in [
        IndexSpace {
            base: [0, 1, 0, 0, 0],
            ..space
        },
        IndexSpace {
            grid: [1, 4, 7, 1, 1],
            ..space
        },
        IndexSpace {
            grid: [1, 4, 8, 2, 1],
            ..space
        },
    ] {
        assert!(
            kernel
                .launch(
                    &owned,
                    code,
                    &tensors,
                    &[0x40e0],
                    bad_space,
                    Cache::Prefetch
                )
                .is_err()
        );
    }
    let bad_out = [tensors[0], Tensor::dense(dst, &[128, 2, 8]).unwrap()];
    assert!(
        kernel
            .launch(&owned, code, &bad_out, &[0x40e0], space, Cache::Prefetch)
            .is_err()
    );
}

#[test]
fn kernel_config_small_vlm_tracks_h6_requirement() {
    let (owned, code, views) = allocations();
    let kernel_config_word = |program: &[u32]| -> u32 {
        program
            .windows(2)
            .find(|pair| pair[1] == 0x81bb_1400)
            .expect("KERNEL_CONFIG write")[0]
    };

    // H6-free kernel keeps small_vlm (bit 0) clear across prefetch and resident launches.
    let tf = addon();
    assert!(!tf.needs_h6());
    assert!(!tf.small_vlm());
    for cache in [Cache::Prefetch, Cache::Resident] {
        let launch = tf
            .launch(&owned, code, &views, &[BIAS], SPACE, cache)
            .unwrap();
        assert!(!launch.small_vlm());
        assert_eq!(kernel_config_word(launch.program()), 0x0106_2006);
    }

    // H6-requiring kernel sets small_vlm (bit 0) across prefetch and resident launches.
    let mut text = [0u8; 32];
    for (id, switches) in [(1u128, 0u128), (0x8a, 1), (0x120, 1)] {
        let lookup = (9 << 18) | (id << 23) | (switches << 38);
        text[16..].copy_from_slice(&lookup.to_le_bytes());
        let mut spec = BF16_ADD;
        spec.text_sha384 = sha384(&text);
        let h6 = spec.authenticate(Kernel::binary(&text).unwrap()).unwrap();
        assert!(h6.needs_h6());
        assert!(h6.small_vlm());
        // Standalone launch still fails closed without verified H6 tables.
        assert!(matches!(
            h6.launch(&owned, code, &views, &[BIAS], SPACE, Cache::Prefetch),
            Err(Error::Sync)
        ));
        for cache in [Cache::Prefetch, Cache::Resident] {
            let launch = h6
                .bind(&owned, code, &views, &[BIAS], SPACE, cache)
                .unwrap();
            assert!(launch.needs_h6());
            assert!(launch.small_vlm());
            assert_eq!(kernel_config_word(launch.program()), 0x0106_2007);
        }
    }
}

#[test]
fn partial_u32_contract_preserves_descriptors_and_narrows_only_the_selected_store() {
    // A custom four-tensor signature with an output in the middle.
    use Element::{I32, U32};
    use Operand::{Input, Output};
    let operands = [Input(I32), Output(I32), Output(U32), Output(I32)];
    let spec = contract(&operands, 2);
    let slice = U32Slice {
        output: 2,
        offset_scalar: 1,
        words: 16,
    };
    let file = || Kernel::binary(&TEXT).unwrap();
    let auth = spec.authenticate_u32_slice(file(), slice).unwrap();
    let ordinary = spec.authenticate(file()).unwrap();
    let other = KernelSpec {
        text_sha384: sha384(&[0; 64]),
        ..BF16_ADD
    }
    .authenticate(Kernel::binary(&[0; 64]).unwrap())
    .unwrap();
    let window = KernelWindow::new(&[(0, &other), (1024, &auth)]).unwrap();
    let member = window.entry(&auth).unwrap();
    let (owned, code, [data, sram]) = allocations();
    let dst = data.buffer;
    let side = |i: u64| Tensor::dense(sram.buffer.subspan(i * 128, 32).unwrap(), &[8]).unwrap();
    let space = IndexSpace {
        grid: [1; 5],
        box_size: [1; 5],
        ..SPACE
    };
    let tensors = |span, n| {
        [
            side(0),
            side(1),
            Tensor::dense(span, &[n]).unwrap(),
            side(2),
        ]
    };
    let launch =
        |t: &[Tensor], off, space| auth.launch(&owned, code, t, &[0, off], space, Cache::Prefetch);
    for offset in 0..32 {
        let len = u64::from(offset + 16) * 4;
        let t = tensors(dst.subspan(0, len).unwrap(), offset + 16);
        let checked = launch(&t, offset, space).unwrap();
        let full = ordinary
            .launch(&owned, code, &t, &[0, offset], space, Cache::Prefetch)
            .unwrap();
        assert_eq!(checked.program(), full.program());
        assert_eq!(checked.context(), full.context());
        let actual = dst.subspan(len - 64, 64).unwrap();
        assert_eq!(checked.views[2].span, actual);
        assert_eq!(checked.views[2].descriptor, t[2]);
        let shared = member
            .launch(&owned, code, &t, &[0, offset], space, Cache::Prefetch)
            .unwrap();
        assert_eq!(shared.views[2].span, actual);
        assert_eq!(shared.views[2].descriptor, t[2]);
        assert_eq!(&shared.program()[40..], &checked.program()[40..]);
        let next = dst.subspan(256, len).unwrap();
        let moved = launch(&tensors(next, offset + 16), offset, space).unwrap();
        let base = next.address();
        assert_eq!(
            moved.program_after(&checked).unwrap(),
            [
                (base >> 32) as u32,
                0x81b6_8000,
                base as u32,
                0x81b6_7c00,
                0,
                0xc1bb_a000
            ]
        );
        if offset > 0 {
            // Logical stores are both 16 words. The physical descriptor
            // shrank by a word and must be fully reprogrammed.
            let short = launch(&tensors(dst, 15 + offset), offset - 1, space).unwrap();
            assert_eq!(short.program_after(&checked).unwrap(), short.program());
        }
        assert_eq!(slice.descriptor(dst, actual).unwrap(), (t[2], offset));
        assert_eq!(full.views[2].span, t[2].buffer);
        for i in [0, 1, 3] {
            assert_eq!(checked.views[i].span, t[i].buffer);
        }
    }
    for bad in [
        U32Slice { output: 0, ..slice },
        U32Slice { output: 1, ..slice },
        U32Slice { output: 4, ..slice },
        U32Slice {
            offset_scalar: 2,
            ..slice
        },
        U32Slice { words: 0, ..slice },
        U32Slice { words: 65, ..slice },
    ] {
        assert!(spec.authenticate_u32_slice(file(), bad).is_err());
    }
    for (span, n, offset) in [
        (dst, 48, 32),
        (dst, 16, u32::MAX),
        (dst, 31, 16),
        (dst, 33, 16),
        (dst.subspan(0, 127).unwrap(), 32, 16),
        (dst.subspan(1, 128).unwrap(), 32, 16),
        (dst.subspan(4, 128).unwrap(), 32, 16),
        (sram.buffer.subspan(1024, 128).unwrap(), 32, 16),
        (code, 32, 16),
    ] {
        assert!(launch(&tensors(span, n), offset, space).is_err());
    }
    let mut t = tensors(dst, 32);
    assert!(launch(&t, 16, SPACE).is_err());
    t[0] = Tensor::dense(dst, &[32]).unwrap();
    assert!(launch(&t, 16, space).is_err());
}

#[test]
fn slice_descriptor_checks_both_the_prefix_and_destination() {
    let (_, _, [data, sram]) = allocations();
    let slice = U32Slice {
        output: 1,
        offset_scalar: 0,
        words: 16,
    };
    let target = data.buffer.subspan(124, 64).unwrap();
    assert!(slice.descriptor(target, target).is_err());
    assert!(
        slice
            .descriptor(data.buffer.subspan(0, 187).unwrap(), target)
            .is_err()
    );
    for (offset, len) in [(1, 64), (2, 64), (3, 64), (4, 60), (4, 68)] {
        assert!(
            slice
                .descriptor(data.buffer, data.buffer.subspan(offset, len).unwrap())
                .is_err()
        );
    }
    assert!(
        slice
            .descriptor(sram.buffer, sram.buffer.subspan(0, 64).unwrap())
            .is_err()
    );
}

#[test]
fn train_reuses_only_compatible_physical_descriptors() {
    let (owned, code, views) = allocations();
    let k = addon();
    let make = |t: &[Tensor], bias| {
        k.launch(&owned, code, t, &[bias], SPACE, Cache::Prefetch)
            .unwrap()
    };
    let a = make(&views, BIAS);
    assert_eq!(a.program_after(&a).unwrap(), [0, 0xc1bb_a000]);
    assert_eq!(
        make(&views, 0x3f80).program_after(&a).unwrap(),
        [0x3f80, 0x81bb_2000, 0, 0xc1bb_a000],
    );
    let mut spec = BF16_ADD;
    spec.text_sha384 = sha384(&TEXT);
    spec.validate = |_, _, _| Ok(());
    let other = spec.authenticate(Kernel::binary(&TEXT).unwrap()).unwrap();
    let mut pitched = views;
    pitched[0].size[1] -= 4;
    let b = other
        .launch(&owned, code, &pitched, &[BIAS], SPACE, Cache::Resident)
        .unwrap();
    pitched[0].stride[1] += 1;
    let c = other
        .launch(&owned, code, &pitched, &[BIAS], SPACE, Cache::Resident)
        .unwrap();
    assert_eq!(b.program_after(&a).unwrap(), b.program());
    assert_eq!(c.program_after(&b).unwrap(), c.program());
}

#[test]
fn typed_plan_checks_the_last_active_argument_and_binding() {
    let (_, code, [x, y]) = allocations();
    let h = x.buffer;
    let s = y.buffer;
    let make = |buffer| TypedBinding {
        tensor: Tensor::dense(buffer, &[128, 24]).unwrap(),
        step: 6144,
    };
    let bindings = [make(h), make(s)];
    let kernel = addon();
    let plan = TypedPlan {
        grid: [1; 5],
        split: 1,
        ecb: 0x5000_4000,
        completion: Some(17001),
        hbm: Some(h),
        sram: Some(s),
        code,
        bindings: &bindings,
        repeat: 3,
        scalars: Scalars::PerDispatch {
            width: 1,
            words: &[0x3f80, 0x4000, 0x4100],
        },
        refresh: Refresh::Resident,
    };
    let page = plan.encode(&kernel, 5).unwrap();
    assert_eq!(&page[24 + 14..24 + 16], &[6144, 0]);
    assert_eq!(&page[40 + 14..40 + 16], &[6144, 1]);
    assert_eq!(&page[287..290], &[0x3f80, 0x4000, 0x4100]);
    let mut short = bindings;
    short[1].tensor.buffer = s.subspan(0, 3 * 6144 - 1).unwrap();
    for invalid in [
        TypedPlan {
            bindings: &short,
            ..plan
        },
        TypedPlan {
            bindings: &bindings[..1],
            ..plan
        },
        TypedPlan {
            scalars: Scalars::PerDispatch {
                width: 1,
                words: &[0, 1, 0x7f80],
            },
            ..plan
        },
        TypedPlan {
            scalars: Scalars::Fixed(&[1, 2]),
            ..plan
        },
        TypedPlan {
            scalars: Scalars::PerDispatch {
                width: 1,
                words: &[0, 1],
            },
            ..plan
        },
        TypedPlan {
            grid: [1, 2, 1, 1, 1],
            ..plan
        },
        TypedPlan { split: 5, ..plan },
        TypedPlan {
            hbm: Some(code),
            ..plan
        },
        TypedPlan { code: h, ..plan },
        TypedPlan { sram: None, ..plan },
        TypedPlan { repeat: 65, ..plan },
    ] {
        assert!(invalid.encode(&kernel, 5).is_err(), "accepted {invalid:?}");
    }
    let mut fixed = bindings;
    fixed[0].step = 0;
    TypedPlan {
        bindings: &fixed,
        scalars: Scalars::Fixed(&[0x3f80]),
        ..plan
    }
    .encode(&kernel, 5)
    .unwrap();
}

#[test]
fn typed_pages_exclude_special_and_partial_contracts() {
    let (_, code, [x, y]) = allocations();
    let operands = [Operand::Input(Element::U32), Operand::Output(Element::U32)];
    let spec = contract(&operands, 1);
    let bindings = [x, y].map(|v| TypedBinding {
        tensor: Tensor::dense(v.buffer, &[64, 24]).unwrap(),
        step: 0,
    });
    let plan = TypedPlan {
        grid: [1; 5],
        split: 1,
        ecb: 0x5000_0900,
        completion: None,
        hbm: Some(x.buffer),
        sram: Some(y.buffer),
        code,
        bindings: &bindings,
        repeat: 1,
        scalars: Scalars::Fixed(&[0]),
        refresh: Refresh::Full,
    };
    let file = || Kernel::binary(&TEXT).unwrap();
    plan.encode(&spec.authenticate(file()).unwrap(), 1).unwrap();
    let partial = spec
        .authenticate_u32_slice(
            file(),
            U32Slice {
                output: 1,
                offset_scalar: 0,
                words: 16,
            },
        )
        .unwrap();
    assert_eq!(plan.encode(&partial, 1), Err(Error::Job));
    let mut lookup = TEXT;
    lookup[16..].copy_from_slice(&((9u128 << 18) | (1u128 << 23)).to_le_bytes());
    let special = KernelSpec {
        text_sha384: sha384(&lookup),
        ..spec
    }
    .authenticate(Kernel::binary(&lookup).unwrap())
    .unwrap();
    assert!(special.needs_h6());
    assert_eq!(plan.encode(&special, 1), Err(Error::Job));
}

#[path = "tests/windows.rs"]
mod windows;
