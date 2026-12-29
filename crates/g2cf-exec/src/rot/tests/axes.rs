// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

#[test]
fn exif_tags_and_worker_codes_are_independent_bijections() {
    let wires = [
        IDENTITY, MIRROR_X, HALF, MIRROR_Y, TRANSPOSE, CW90, TRANSVERSE, CCW90,
    ];
    for (i, wire) in wires.into_iter().enumerate() {
        let turn = Orientation::try_from(i as u8 + 1).unwrap();
        assert_eq!(turn.wire_code(), wire);
        assert_eq!(Orientation::from_wire(wire).unwrap(), turn);
        assert_eq!(turn as u8, i as u8 + 1);
    }
    for code in [0, 9, 10, 127, 255, 256, 257, u32::MAX] {
        assert!(Orientation::from_wire(code).is_err());
    }
}

fn axes() -> Plan {
    Plan::axes_queue(
        span(POOL, 131072),
        PAIR,
        span(SHARED + 0x10000, 2048),
        CG,
        128,
        4096,
    )
    .unwrap()
}

#[test]
fn caps_boot_and_counter_contracts_do_not_cross_profiles() {
    let eight = axes();
    let stock = Plan::stock_queue(
        span(POOL, 131072),
        PAIR,
        span(SHARED + 0x10000, 2048),
        CG,
        128,
        4096,
    )
    .unwrap();
    let nodes = std::array::from_fn(|i| {
        let (mut ctrl, words) = boot(i as u32);
        assert!(Boot::decode_axes(ctrl, words).is_err());
        ctrl.caps = CAPS_STOCK;
        assert!(Boot::decode_axes(ctrl, words).is_err());
        ctrl.caps = CAPS_AXES;
        assert!(Boot::decode(ctrl, words).is_err());
        assert!(Boot::decode_stock(ctrl, words).is_err());
        Boot::decode_axes(ctrl, words).unwrap()
    });
    eight.check_boot(&nodes, [0; 2]).unwrap();
    assert!(stock.check_boot(&nodes, [0; 2]).is_err());
    let mut mixed = nodes;
    mixed[1].ready.caps = CAPS_STOCK;
    assert!(eight.check_boot(&mixed, [0; 2]).is_err());
    for n in [1, 127, 128, 129, MAX_JOBS] {
        assert_eq!(eight.stock_cg(n).unwrap(), CG + (n - 1) % 128);
        assert_eq!(
            eight.table(n, [PLANE; 2]).unwrap(),
            stock.table(n, [PLANE; 2]).unwrap()
        );
    }
    assert_eq!(eight.stock_cg(MAX_JOBS + 1), Err(Error::Completion));
    assert!(Orientation::try_from(0).is_err());
    assert!(Orientation::try_from(9).is_err());
    for tag in 1..=8 {
        let turn = Orientation::try_from(tag).unwrap();
        assert_eq!(turn as u8, tag);
        let op = OrientedPlane::oriented(256, 120, 512, 32768, turn);
        let image = ImagePlan::oriented(8, 8, 1, 8, turn).unwrap();
        assert_eq!(image.check_worker(&eight), Ok(()));
        let req = eight.oriented_request(1, MAX_JOBS, op).unwrap();
        assert_eq!(req.turn, [5, 6, 8, 7, 3, 1, 4, 2][tag as usize - 1]);
        for p in [&stock, &plan(queue()), &plan(Path::Direct)] {
            let quarter = matches!(tag, 6 | 8);
            assert_eq!(image.check_worker(p).is_ok(), quarter);
            assert_eq!(image.model(p, &[0; 64]).is_ok(), quarter);
            assert_eq!(p.oriented_request(1, MAX_JOBS, op).is_ok(), quarter);
            assert_eq!(req.valid(&p.binding(1).unwrap(), MAX_JOBS + 1), quarter);
        }
    }
    let two_pass = ImagePlan::new(8, 8, 1, 8, Angle::HalfTurn).unwrap();
    assert_eq!(two_pass.check_worker(&stock), Ok(()));
    assert_eq!(two_pass.model(&stock, &[42; 64]).unwrap(), [42; 64]);
}

#[test]
fn reversed_row_guard_is_part_of_the_lane_in_both_orders() {
    let plan = axes();
    for turn in [Orientation::MirrorY, Orientation::HalfTurn] {
        let mut p = OrientedPlane::oriented(128, 8, 256, 1664, turn);
        let ok = |p| plan.oriented_request(0, 1, p).is_ok();
        assert!(ok(p));
        assert!(!ok(Plane { src: 128, ..p }));
        assert!(!ok(Plane { dst: 1536, ..p }));
        p.dst = 128;
        p.src = 1536;
        assert!(ok(p));
        assert!(!ok(Plane { src: 1408, ..p }));
        p.src_stride = 256;
        assert!(!ok(p));
        assert!(ok(Plane { src: 1664, ..p }));
        assert!(!ok(Plane {
            src: u32::MAX - 127,
            ..p
        }));
        assert!(!ok(Plane {
            src_stride: u32::MAX,
            ..p
        }));
    }
    let mut p = OrientedPlane::oriented(256, 8, 512, 32768, Orientation::MirrorX);
    p.dst_stride = 128;
    assert!(plan.oriented_request(0, 1, p).is_err());
    p.dst_stride = 4096;
    assert!(plan.oriented_request(0, 1, p).is_ok());
    p.dst_stride = 4736;
    assert!(plan.oriented_request(0, 1, p).is_err());
}

#[test]
fn every_bit_of_the_confirmed_packet_is_bound_to_the_selected_orientation() {
    let hw = axes();
    for (w, h) in [(24, 16), (256, 120)] {
        let input = vec![1; (w * h) as usize];
        for tag in 1..=8 {
            let p = OrientedPlane::oriented(w, h, 512, 32768, Orientation::try_from(tag).unwrap());
            let mut packet = hw.oriented_packet(0, 1, p).unwrap();
            hw.oriented_model(0, p, &input, &packet).unwrap();
            for index in 0..packet.len() {
                for bit in 0..32 {
                    packet[index] ^= 1 << bit;
                    assert_eq!(
                        hw.oriented_model(0, p, &input, &packet),
                        Err(Error::Program),
                        "width {w}, tag {tag}, word {index}, bit {bit}"
                    );
                    packet[index] ^= 1 << bit;
                }
            }
        }
    }
}

#[test]
fn ragged_pixels_and_multitile_channels_survive_every_orientation() {
    let hw = axes();
    for (w, h, bpp) in [
        (1, 1, 3),
        (257, 1, 2),
        (1, 241, 3),
        (257, 121, 1),
        (86, 121, 3),
        (65, 121, 4),
        (37, 7, 9),
        (3, 17, 269),
        (1, 3, 513),
    ] {
        let stride = w * bpp + 17;
        let input: Vec<_> = (0..(h - 1) * stride + w * bpp)
            .map(|i| ((i * 31 + i / 256 + i / 3) % 251) as u8)
            .collect();
        for tag in 1..=8 {
            let turn = Orientation::try_from(tag).unwrap();
            let plan = ImagePlan::oriented(w, h, bpp, stride, turn).unwrap();
            let [ow, oh] = if tag <= 4 { [w, h] } else { [h, w] };
            assert_eq!(plan.output_size(), [ow, oh]);
            assert_eq!(plan.input_bytes(), input.len());
            let last = MAX_JOBS - plan.jobs();
            let out = plan.model_after(&hw, last, &input).unwrap();
            assert_eq!(out.len(), w * h * bpp);
            assert!(plan.model_after(&hw, last + 1, &input).is_err());
            assert!(plan.model(&hw, &input[1..]).is_err());
            for y in 0..oh {
                for x in 0..ow {
                    let (sx, sy) = match tag {
                        1 => (x, y),
                        2 => (w - 1 - x, y),
                        3 => (w - 1 - x, h - 1 - y),
                        4 => (x, h - 1 - y),
                        5 => (y, x),
                        6 => (y, h - 1 - x),
                        7 => (w - 1 - y, h - 1 - x),
                        8 => (w - 1 - y, x),
                        _ => unreachable!(),
                    };
                    let src = sy * stride + sx * bpp;
                    let dst = (y * ow + x) * bpp;
                    assert_eq!(&input[src..src + bpp], &out[dst..dst + bpp]);
                }
            }
            if tag == 3 {
                let original = ImagePlan::new(w, h, bpp, stride, Angle::HalfTurn).unwrap();
                assert!(original.jobs() > plan.jobs());
                assert_eq!(out, original.model(&hw, &input).unwrap());
            }
        }
    }
}
