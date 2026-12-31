// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use BLayout::{Kn, Nk};

fn views([m, k, n]: [u32; 3], count: u32, layout: BLayout) -> [Fp32Matrix; 3] {
    let ldb = if layout == Nk { k } else { n };
    let view = |address, elements, stride| {
        Fp32Matrix::new(address, 4 * u64::from(elements) * u64::from(count), stride)
    };
    [view(A, m * k, k), view(B, k * n, ldb), view(C, m * n, n)]
}

fn bind(count: u32, shape: [u32; 3], layout: BLayout, transpose: bool) -> DenseF32Batch {
    let [mut a, b, c] = views(shape, count, layout);
    if transpose {
        a.row_stride = shape[0];
        DenseF32Batch::transposed_a(count, shape, layout, a, b, c).unwrap()
    } else {
        DenseF32Batch::new(count, shape, layout, a, b, c).unwrap()
    }
}

// Paired first-party offline register observations, SynapseAI 1.24.2.
// Normalization and FNV-1a are shared with the unbatched geometry tests.
#[test]
fn matches_native_batch_registers() {
    #[rustfmt::skip]
    let observed = [
        (1, [64, 64, 64], Kn, [0x32f4a90b0237ae6e, 0x7347dcaf7cdab8ee], [0x9b2f6d0506ee6ff2, 0xe08eb52dbeef7572]),
        (1, [128, 128, 128], Kn, [0x7079e5684fde0873, 0x1881129fda4d3a73], [0x9e0eda91fe1aa2ee, 0xc38af6e4517a57ee]),
        (5, [64, 128, 64], Nk, [0x4690765c4d984fb3, 0x83eee6c37cfa6a33], [0x8799c136c3a260cf, 0xae0b4d9629436ccf]),
        (5, [64, 64, 128], Nk, [0xeefde0396b099118, 0x12a678f45ea7cbd8], [0xb14c39f0781f4e26, 0xaee5f2b56fa592a6]),
        (9, [64, 64, 64], Kn, [0x208b026c52f0e612, 0xe93770944d106b92], [0xe62449f5830fb9ea, 0xa5e472431d9ab1ea]),
        (9, [128, 128, 128], Kn, [0x6d50dd5e97648508, 0xc7bf5bba731d6b08], [0xee15a53f28897459, 0x5dd2fdae4f587459]),
        (9, [128, 128, 128], Nk, [0x24a982d6cbc27626, 0x3f319653ec70c726], [0x2399a1df76e52f53, 0x68fb6a1914fc3b53]),
        (48, [64, 64, 64], Kn, [0x1d186084b4ade6ac, 0xbd0506cd5a499eac], [0x2f1360751f097844, 0x17f1f05b1eda5ac4]),
        (48, [64, 128, 64], Nk, [0xb3d920e6b19241ea, 0x026749274e0146ea], [0xd7977c8282460a92, 0x62e647afd96a1392]),
        (48, [128, 64, 64], Kn, [0x3625efe74724e2b0, 0xd4ef3594c91144f0], [0x08ddcee8bd02057e, 0x3d8f5b0d448d2c7e]),
        (48, [64, 64, 128], Nk, [0x717e3abf3e6d9701, 0x8cb02da17775f081], [0xff84e8d28fcd724f, 0xed991872cb999d0f]),
        (48, [128, 128, 128], Kn, [0x837e81faccc2458e, 0xdf6a633f81664f8e], [0x10a502181fce5e3f, 0x429cacced998723f]),
        (48, [128, 128, 128], Nk, [0xc423004a37cf0820, 0x7044417b4c752d20], [0xaf919d546c719dd5, 0xa2a47761d411a9d5]),
        (256, [64, 64, 64], Kn, [0x3ea8cf9590eb1f3d, 0xfe68f7e32b76173d], [0xfef6ee7969b5e2e5, 0xe4e74a3166405ae5]),
        (256, [128, 64, 64], Kn, [0x24185889b59bb10b, 0x603a9da78bfa340b], [0x6783a13c2b11851d, 0x75ed18322257435d]),
        (256, [128, 128, 128], Nk, [0xa826d44fc84a4f28, 0xe9dd5b173daef228], [0x7123028d2b916635, 0x8e1bb3caccb31435]),
    ];
    for (count, shape, layout, normal, transposed) in observed {
        for (at, hashes) in [(false, normal), (true, transposed)] {
            let g = bind(count, shape, layout, at);
            for (cp, expected) in hashes.into_iter().enumerate() {
                assert_eq!(
                    fingerprint(g.descriptor(0, cp as u32, 0).unwrap()),
                    expected,
                    "engine {cp}, {shape:?} {layout:?} × {count}, transpose A={at}"
                );
            }
        }
    }
}

#[test]
fn bounds_apply_to_all_members_and_both_layouts() {
    use DenseF32Error::*;
    let [a, b, c] = views([128, 64, 128], 256, Nk);
    let make = |count, shape, layout, [x, y, z]: [Fp32Matrix; 3]| {
        DenseF32Batch::new(count, shape, layout, x, y, z)
    };
    assert_eq!(
        DenseF32Batch::transposed_a(256, [128, 64, 128], Nk, a, b, c),
        Err(Stride)
    );
    // Above 256 members only whole groups of eight, through 1024.
    for count in [0, 257, 260, 263, 383, 769, 1020, 1025, 1032, 2048, u32::MAX] {
        assert_eq!(make(count, [128, 64, 128], Nk, [a, b, c]), Err(Count));
    }
    let [x, y, z] = views([64, 64, 64], 1024, Kn);
    for count in [264, 384, 768, 1016, 1024] {
        let g = make(count, [64, 64, 64], Kn, [x, y, z]).unwrap();
        assert_eq!((g.count(), g.tile_count()), (count, 1));
        let last = g.member(count - 1).unwrap();
        assert_eq!(
            last[2].address + last[2].bytes,
            C + 4 * 64 * 64 * u64::from(count)
        );
        assert_eq!(g.member(count), None);
    }
    // Capacity still covers the whole, larger stack.
    let short = Fp32Matrix {
        bytes: z.bytes - 1,
        ..z
    };
    assert_eq!(make(1024, [64, 64, 64], Kn, [x, y, short]), Err(Capacity));
    for i in 0..3 {
        for bad in [0, 1, 63, 96, 129, u32::MAX] {
            let mut shape = [128, 64, 128];
            shape[i] = bad;
            assert_eq!(make(1, shape, Nk, [a, b, c]), Err(Shape));
        }
        for (value, err) in [
            (
                Fp32Matrix {
                    bytes: [a, b, c][i].bytes - 1,
                    ..[a, b, c][i]
                },
                Capacity,
            ),
            (
                Fp32Matrix {
                    row_stride: [a, b, c][i].row_stride + 1,
                    ..[a, b, c][i]
                },
                Stride,
            ),
            (
                Fp32Matrix {
                    address: A + 4,
                    ..[a, b, c][i]
                },
                Address,
            ),
            (
                Fp32Matrix {
                    address: SRAM_BASE_ADDR + 64,
                    ..[a, b, c][i]
                },
                Address,
            ),
            (
                Fp32Matrix {
                    address: SRAM_BASE_ADDR - 128,
                    ..[a, b, c][i]
                },
                Address,
            ),
            (
                Fp32Matrix {
                    address: SRAM_BASE_ADDR + SRAM_SIZE - [a, b, c][i].bytes + 128,
                    ..[a, b, c][i]
                },
                Address,
            ),
            (
                Fp32Matrix {
                    bytes: u64::MAX,
                    ..[a, b, c][i]
                },
                Address,
            ),
        ] {
            let mut parts = [a, b, c];
            parts[i] = value;
            assert_eq!(make(256, [128, 64, 128], Nk, parts), Err(err));
        }
    }
    assert_eq!(make(256, [128, 64, 128], Kn, [a, b, c]), Err(Stride));
    for x in [a, b] {
        let end = x.address + x.bytes;
        let out = |address| Fp32Matrix { address, ..c };
        assert_eq!(
            make(256, [128, 64, 128], Nk, [a, b, out(end - 128)]),
            Err(Overlap)
        );
        assert!(make(256, [128, 64, 128], Nk, [a, b, out(end)]).is_ok());
    }
    let g = make(256, [128, 64, 128], Nk, [a, a, c]).unwrap();
    assert_eq!(g.matrix_spans(), [(A, a.bytes), (A, a.bytes), (C, c.bytes)]);
    assert_eq!(g.member(256), None);
    let last = g.member(255).unwrap();
    assert_eq!(last.map(|v| v.bytes), g.byte_steps());
    assert_eq!(last[0].address + last[0].bytes, A + a.bytes);
    assert_eq!(last[2].address + last[2].bytes, C + c.bytes);
    // The exclusive end may lie exactly at the end of the HBM aperture.
    let limit = 0x1001_6100_0000_0000;
    let last_output = Fp32Matrix {
        address: limit - c.bytes,
        ..c
    };
    assert!(make(256, [128, 64, 128], Nk, [a, b, last_output]).is_ok());
    let beyond = Fp32Matrix {
        address: last_output.address + 128,
        ..c
    };
    assert_eq!(make(256, [128, 64, 128], Nk, [a, b, beyond]), Err(Address));
    assert_eq!(g.descriptor(1, 0, 0), Err(Error::Tile));
    assert_eq!(g.descriptor(0, 2, 0), Err(Error::Engine));
    for sob in [1, 0xfc10_0002, 0xfc10_8000, 0xfc90_0000] {
        assert_eq!(g.descriptor(0, 1, sob), Err(Error::Sob));
    }
}

#[test]
fn sram_operands_are_accepted_when_aligned_and_in_bounds() {
    use DenseF32Error::*;
    let shape @ [m, k, n] = [128, 64, 128];
    let count = 8;
    let a_bytes = 4 * u64::from(m * k * count);
    let b_bytes = 4 * u64::from(k * n * count);
    let c_bytes = 4 * u64::from(m * n * count);
    let hot = SRAM_BASE_ADDR;
    let sram_a = hot;
    let sram_b = hot + a_bytes;
    let sram_c = hot + a_bytes + b_bytes;
    let sram_last_c = hot + SRAM_SIZE - c_bytes;

    for layout in [Kn, Nk] {
        let ldb = if layout == Nk { k } else { n };
        for [addr_a, addr_b, addr_c] in [
            [sram_a, B, C],
            [A, sram_b, C],
            [A, B, sram_c],
            [sram_a, sram_b, sram_c],
            [sram_a, sram_b, sram_last_c],
        ] {
            let va = Fp32Matrix::new(addr_a, a_bytes, k);
            let vb = Fp32Matrix::new(addr_b, b_bytes, ldb);
            let vc = Fp32Matrix::new(addr_c, c_bytes, n);
            let g = DenseF32Batch::new(count, shape, layout, va, vb, vc).unwrap();
            assert_eq!(
                g.matrix_spans(),
                [(addr_a, a_bytes), (addr_b, b_bytes), (addr_c, c_bytes)]
            );
            let last = g.member(count - 1).unwrap();
            assert_eq!(last[2].address + last[2].bytes, addr_c + c_bytes);
            for cp in 0..2 {
                let desc = g.descriptor(0, cp, 0).unwrap();
                let w = desc.words();
                assert_eq!(
                    [address(w, 4), address(w, 6), address(w, 2)],
                    [addr_a, addr_b, addr_c]
                );
            }
            let added = g.add_to_output().unwrap();
            let strict = g.strict();
            for cp in 0..2 {
                let wa = added.selected_descriptor(0, cp, 0).unwrap();
                let ws = strict.descriptor(0, cp, 0).unwrap();
                assert_eq!(address(wa.words(), 2), addr_c);
                assert_eq!(address(ws.words(), 2), addr_c);
            }
        }
    }

    // Transposed A and K-half selections also accept SRAM operands.
    let sq = 4 * 128 * 128 * 8u64;
    let va = Fp32Matrix::new(hot, sq, 128);
    let vb = Fp32Matrix::new(hot + sq, sq, 128);
    let vc = Fp32Matrix::new(hot + 2 * sq, sq, 128);
    let g = DenseF32Batch::transposed_a(8, [128; 3], Kn, va, vb, vc).unwrap();
    let half = g.k_half(KHalf::Upper).unwrap();
    for cp in 0..2 {
        let w = half.selected_descriptor(0, cp, 0).unwrap();
        assert_eq!(
            [address(w.words(), 4), address(w.words(), 6), address(w.words(), 2)],
            [hot, hot + sq, hot + 2 * sq]
        );
    }

    // Misaligned, out-of-bounds, wrapping and overlapping SRAM operands are refused.
    let make = |aa, ab, ac| {
        DenseF32Batch::new(
            count,
            shape,
            Kn,
            Fp32Matrix::new(aa, a_bytes, k),
            Fp32Matrix::new(ab, b_bytes, n),
            Fp32Matrix::new(ac, c_bytes, n),
        )
    };
    assert_eq!(make(sram_a + 4, sram_b, sram_c), Err(Address));
    assert_eq!(make(sram_a, sram_b + 64, sram_c), Err(Address));
    assert_eq!(make(sram_a, sram_b, sram_c + 64), Err(Address));
    assert_eq!(make(hot - 128, sram_b, sram_c), Err(Address));
    assert_eq!(make(sram_a, sram_b, sram_last_c + 128), Err(Address));
    assert_eq!(make(u64::MAX - 127, sram_b, sram_c), Err(Address));
    assert_eq!(make(sram_a, sram_b, sram_a + a_bytes - 128), Err(Overlap));
    assert_eq!(make(sram_a, sram_b, sram_b + b_bytes - 128), Err(Overlap));
}

// Walk the encoded batch axis on all four cores. In paired-port mode
// each A/B/C port triple belongs to its own member. Otherwise the two
// streams cover alternate rows and successive 64-column strips.
#[test]
fn every_stack_member_is_covered_exactly_once_before_the_final_signal() {
    for [m, k, n] in (0..8).map(|bits| core::array::from_fn(|i| 64 << ((bits >> i) & 1))) {
        for (at, layout) in [(false, Kn), (false, Nk), (true, Kn), (true, Nk)] {
            for count in (1..=256).chain((264..=1024).step_by(8)) {
                let g = bind(count, [m, k, n], layout, at);
                assert_eq!(g.transposes_a(), at);
                assert_eq!(g.row_strides()[0], if at { m } else { k });
                let mut seen = [false; 1024];
                for cp in 0..2 {
                    let sob = 0xfc10_0000 + cp * 0x40_0000;
                    let desc = g.descriptor(0, cp, sob).unwrap();
                    let w = desc.words();
                    assert_eq!([address(w, 4), address(w, 6), address(w, 2)], [A, B, C]);
                    assert_eq!(w[10] >> 24, 0xaa);
                    assert_eq!(w[10] & 1, u32::from(!at));
                    assert_eq!(w[10] >> 1 & 1, u32::from(layout == Nk));
                    assert_eq!(&w[80..85], &[0x1bf7f, sob, 0x8000_0001, sob, 0x8000_0001]);
                    let pairs = w[9] >> 19 & 1;
                    let groups = (w[158] >> 16) + 1;
                    assert_eq!(w[158] & 0xff00_ffff, 0, "eight-bit group count");
                    assert_eq!(w[10] >> 8 & 7, pairs & groups);
                    assert_eq!((w[160] >> 6) & 7, 2);
                    for core in 0..2 {
                        for port in 0..=1 {
                            let input = 85 + 5 * core;
                            let output = 137 + 5 * core;
                            let ports = [
                                input + 40 * port,
                                input + 20 + 10 * port,
                                output + 10 * port,
                            ];
                            let rows = if pairs == 0 { port as u32 } else { 0 };
                            assert_eq!(
                                (w[ports[0]], w[ports[0] + 1]),
                                if at { (64 * rows, 0) } else { (0, rows * k) }
                            );
                            assert_eq!((w[ports[2]], w[ports[2] + 1]), (0, rows * n));
                            let column = 64 * rows;
                            assert_eq!(
                                (w[ports[1]], w[ports[1] + 1]),
                                if layout == Nk {
                                    (0, column * k)
                                } else {
                                    (column, 0)
                                }
                            );
                            for step in 0..groups {
                                let members = core::array::from_fn::<_, 3, _>(|i| {
                                    let t = [14, 36, 58][i];
                                    let plane = [m * k, k * n, m * n][i];
                                    let offset = w[ports[i] + 2] + step * w[t + 7];
                                    assert_eq!(w[t + 2], plane * count);
                                    assert_eq!(offset % plane, 0);
                                    assert!(offset < w[t + 12]);
                                    offset / plane
                                });
                                let member = members[0];
                                assert_eq!(members, [member; 3]);
                                if member < count && (pairs != 0 || port == 0) {
                                    assert!(!core::mem::replace(&mut seen[member as usize], true));
                                }
                            }
                        }
                    }
                }
                assert!(seen[..count as usize].iter().all(|&v| v));
            }
        }
    }
}

// Every shape, layout and A storage over counts around the selection
// envelope. A selection is explicit, single, geometry-preserving, and
// never leaks through the ordinary descriptor.
#[test]
fn selections_are_explicit_single_and_bounded() {
    use DenseF32SelectionError::{Count, Layout, Repeated};
    for [m, k, n] in (0..8).map(|bits| core::array::from_fn(|i| 64 << ((bits >> i) & 1))) {
        for (at, layout) in [(false, Kn), (false, Nk), (true, Kn), (true, Nk)] {
            for count in [
                1, 7, 8, 16, 24, 48, 64, 96, 184, 192, 193, 200, 256, 264, 376, 384, 392, 768, 1024,
            ] {
                let g = bind(count, [m, k, n], layout, at);
                assert_eq!((g.selection(), g.adds_to_output()), (None, false));
                let groups = count % 8 == 0 && count <= 192;
                let halves = groups && at && layout == Kn && [m, k, n] == [128; 3];
                let add = g.add_to_output();
                assert_eq!(
                    add.is_ok(),
                    count % 8 == 0 && count <= 384,
                    "{count} {:?}",
                    [m, k, n]
                );
                for half in [KHalf::Lower, KHalf::Upper] {
                    let sel = g.k_half(half);
                    assert_eq!(sel.is_ok(), halves);
                    if let Ok(s) = sel {
                        assert_eq!(s.selection(), Some(DenseF32Selection::KHalf(half)));
                        assert!(!s.adds_to_output());
                        // One selection per plan, including a repeat.
                        assert_eq!(s.add_to_output(), Err(Repeated));
                        assert_eq!(s.k_half(KHalf::Lower), Err(Repeated));
                        assert_eq!(s.k_half(KHalf::Upper), Err(Repeated));
                    } else {
                        assert_eq!(sel, Err(if groups { Layout } else { Count }));
                    }
                }
                let Ok(add) = add else {
                    assert_eq!(add, Err(Count));
                    continue;
                };
                assert_eq!(add.selection(), Some(DenseF32Selection::AddToOutput));
                assert!(add.adds_to_output());
                assert_ne!(add, g);
                assert_eq!(add.add_to_output(), Err(Repeated));
                assert_eq!(add.k_half(KHalf::Lower), Err(Repeated));
                for s in [Some(add), g.k_half(KHalf::Upper).ok()]
                    .into_iter()
                    .flatten()
                {
                    assert_eq!(
                        (s.count(), s.dimensions(), s.b_layout(), s.transposes_a()),
                        (g.count(), g.dimensions(), g.b_layout(), g.transposes_a())
                    );
                    assert_eq!(s.row_strides(), g.row_strides());
                    assert_eq!(s.byte_steps(), g.byte_steps());
                    assert_eq!(s.matrix_spans(), g.matrix_spans());
                    assert_eq!(s.member(count - 1), g.member(count - 1));
                    assert_eq!(s.tile_count(), 1);
                    // The ordinary descriptor never encodes a selection.
                    for cp in 0..2 {
                        assert_eq!(s.descriptor(0, cp, 0), Err(Error::Tile));
                    }
                    assert_eq!(s.selected_descriptor(1, 0, 0), Err(Error::Tile));
                    assert_eq!(s.selected_descriptor(0, 2, 0), Err(Error::Engine));
                    assert_eq!(s.selected_descriptor(0, 0, 1), Err(Error::Sob));
                }
                for cp in 0..2 {
                    assert_eq!(g.selected_descriptor(0, cp, 0), g.descriptor(0, cp, 0));
                }
            }
        }
    }
}

// The selected words, relative to the ordinary descriptor: Mme::Desc
// axiUserData for an FP32 ADD on every write, or the input ROI starts and
// spatial sizes of a K half. Everything else is bit-identical.
#[test]
fn selections_change_only_their_descriptor_fields() {
    const ADD: u32 = 0x03f0_3c0f;
    for [m, k, n] in (0..8).map(|bits| core::array::from_fn(|i| 64 << ((bits >> i) & 1))) {
        for (at, layout) in [(false, Kn), (false, Nk), (true, Kn), (true, Nk)] {
            for count in [8, 48, 192] {
                let g = bind(count, [m, k, n], layout, at);
                for cp in 0..2 {
                    let sob = 0xfc10_0000 + cp * 0x40_0000;
                    let plain = *g.descriptor(0, cp, sob).unwrap().words();
                    assert_eq!((plain[165], plain[166]), (0x0004_0404, 0));
                    let add = g.add_to_output().unwrap();
                    let mut words = *add.selected_descriptor(0, cp, sob).unwrap().words();
                    assert_eq!(words[166], ADD);
                    words[166] = 0;
                    assert_eq!(words, plain);
                    for half in [KHalf::Lower, KHalf::Upper] {
                        let Ok(s) = g.k_half(half) else { continue };
                        let mut words = *s.selected_descriptor(0, cp, sob).unwrap().words();
                        let first = half.first_row();
                        for id in [86, 91, 106, 111, 116, 121, 126, 131] {
                            assert_eq!((plain[id], words[id]), (0, 128 * first));
                            words[id] = 0;
                        }
                        assert_eq!((plain[135], plain[136]), (127, 127));
                        assert_eq!((words[135], words[136]), (63, 63));
                        words[135..137].fill(127);
                        assert_eq!(words, plain);
                    }
                }
            }
        }
    }
    assert_eq!(
        (KHalf::Lower.first_row(), KHalf::Upper.first_row()),
        (0, 64)
    );
}

// The strict type changes the two FP32 type fields and nothing else, for
// every storage order, at counts on both sides of 256 and with either
// selection. Copies and rebuilt selections keep it.
#[test]
fn strict_type_survives_every_path_and_changes_only_the_type_fields() {
    let types = |g: &DenseF32Batch, cp: u32| {
        let sob = 0xfc10_0000 + cp * 0x40_0000;
        let mut words = *g.selected_descriptor(0, cp, sob).unwrap().words();
        let types = words[10] >> 24;
        words[10] &= 0x00ff_ffff;
        (types, words)
    };
    for shape in (0..8).map(|bits| core::array::from_fn(|i| 64 << ((bits >> i) & 1))) {
        for (at, layout) in [(false, Kn), (false, Nk), (true, Kn), (true, Nk)] {
            for count in [1, 5, 8, 48, 192, 255, 256, 264, 384, 1024] {
                let plain = bind(count, shape, layout, at);
                let strict = plain.strict();
                assert!(!plain.is_strict() && strict.is_strict());
                assert_ne!(plain, strict);
                assert_eq!(strict.strict(), strict);
                assert_eq!(strict.selection(), None);
                assert_eq!(strict.matrix_spans(), plain.matrix_spans());
                for cp in 0..2 {
                    assert_eq!(
                        strict.descriptor(0, cp, 0),
                        strict.selected_descriptor(0, cp, 0)
                    );
                }
                let select: [fn(DenseF32Batch) -> _; 4] = [
                    Ok,
                    DenseF32Batch::add_to_output,
                    |g| g.k_half(KHalf::Lower),
                    |g| g.k_half(KHalf::Upper),
                ];
                for f in select {
                    // Same envelope and errors, in either order of the calls.
                    assert_eq!(f(strict), f(plain).map(DenseF32Batch::strict));
                    let (Ok(x), Ok(y)) = (f(plain), f(strict)) else {
                        continue;
                    };
                    assert_eq!((x.selection(), x.is_strict()), (y.selection(), false));
                    for cp in 0..2 {
                        let (ordinary, words) = types(&x, cp);
                        assert_eq!((ordinary, types(&y, cp)), (0xaa, (0xee, words)));
                    }
                }
            }
        }
    }
}
