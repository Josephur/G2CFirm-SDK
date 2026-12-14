// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

const ANGLES: [Angle; 3] = [Angle::Cw90, Angle::Ccw90, Angle::HalfTurn];

// Independent inverse mapping of whole, unsplit pixels.
fn expected(plan: &ImagePlan, input: &[u8], stride: usize, bpp: usize, angle: Angle) -> Vec<u8> {
    let [cols, rows] = plan.output_size();
    let mut result = vec![];
    for row in 0..rows {
        for col in 0..cols {
            let (x, y) = match angle {
                Angle::Cw90 => (row, cols - 1 - col),
                Angle::Ccw90 => (rows - 1 - row, col),
                Angle::HalfTurn => (cols - 1 - col, rows - 1 - row),
            };
            let i = y * stride + x * bpp;
            result.extend_from_slice(&input[i..i + bpp]);
        }
    }
    result
}

fn pattern(n: usize) -> Vec<u8> {
    let mut word = 0x12ab_894fu32;
    (0..n)
        .map(|_| {
            word ^= word << 13;
            word ^= word >> 17;
            word ^= word << 5;
            word as u8
        })
        .collect()
}

#[test]
fn odd_edges_split_pixels_and_padded_rows_match_unsplit_images() {
    let hw = plan(queue());
    for (w, h, bpp) in [
        (1, 1, 1),
        (1, 257, 4),
        (513, 1, 3),
        (7, 9, 2),
        (8, 8, 1),
        (85, 119, 3),
        (86, 120, 3),
        (87, 121, 3),
        (256, 120, 1),
        (257, 121, 1),
        (121, 257, 1),
        (171, 241, 3),
        (37, 19, 8),
        (2, 3, 269),
        (511, 240, 1),
    ] {
        for angle in ANGLES {
            let stride = w * bpp + 11;
            let image = ImagePlan::new(w, h, bpp, stride, angle).unwrap();
            assert_eq!(image.input_bytes(), stride * (h - 1) + w * bpp);
            assert_eq!(image.output_bytes(), w * h * bpp);
            assert_eq!(
                image.output_size(),
                if angle == Angle::HalfTurn {
                    [w, h]
                } else {
                    [h, w]
                }
            );
            let mut input = pattern(stride * h + 1);
            let data = &input[1..1 + image.input_bytes()];
            let golden = expected(&image, data, stride, bpp, angle);
            assert_eq!(image.model(&hw, data).unwrap(), golden);
            for row in input[1..].chunks_exact_mut(stride) {
                row[w * bpp..].fill(0x4a);
            }
            assert_eq!(image.model(&hw, &input[1..]).unwrap(), golden);
        }
    }
}

#[test]
fn image_layout_and_full_pair_budget_reject_before_submit() {
    let m = usize::MAX;
    for (w, h, c, s) in [
        (0, 1, 1, 1),
        (1, 0, 1, 1),
        (1, 1, 0, 1),
        (2, 1, 3, 5),
        (m, 1, 2, m),
        (1, 3, 1, m / 2 + 1),
        (1, 2, 1, isize::MAX as usize),
        (1, 2, 1, m),
    ] {
        for t in ANGLES {
            assert!(matches!(ImagePlan::new(w, h, c, s, t), Err(Error::Request)));
        }
    }
    let max = 2 * MAX_JOBS as usize * MAX_WIDTH as usize;
    assert_eq!(
        ImagePlan::new(max, 1, 1, max, Angle::Cw90).unwrap().jobs(),
        MAX_JOBS
    );
    assert!(ImagePlan::new(max + 1, 1, 1, max + 1, Angle::Cw90).is_err());
    assert!(ImagePlan::new(max, 1, 1, max, Angle::HalfTurn).is_err());
    let img = ImagePlan::new(257, 121, 3, 776, Angle::HalfTurn).unwrap();
    // 4 × 2 tiles, then 2 × 3 tiles. Both passes must fit.
    assert_eq!(img.jobs(), 7);
    let pixels = pattern(img.input_bytes());
    let too_late = MAX_JOBS - img.jobs() + 1;
    for (input, done) in [
        (&pixels[1..], 0),
        (&pixels[..], too_late),
        (&pixels[..], u32::MAX),
    ] {
        assert_eq!(
            img.apply(input, done, |_, _| panic!("partial image")),
            Err(Error::Request)
        );
    }
    // A one-row view may omit even a very large trailing pitch.
    let single = ImagePlan::new(1, 1, 1, m, Angle::HalfTurn).unwrap();
    assert_eq!(single.model(&plan(Path::Direct), &[92]).unwrap(), [92]);
}

#[test]
fn stock_queue_image_model_carries_ordinals_across_both_passes() {
    let stock = Plan::stock_queue(
        span(POOL, 131072),
        PAIR,
        span(SHARED + 0x10000, 2048),
        CG,
        128,
        4096,
    )
    .unwrap();
    let im = ImagePlan::new(257, 121, 3, 776, Angle::HalfTurn).unwrap();
    let bytes = pattern(im.input_bytes());
    let want = expected(&im, &bytes, 776, 3, Angle::HalfTurn);
    for start in [0, 124, 127, 128, 255, MAX_JOBS - im.jobs()] {
        assert_eq!(im.model_after(&stock, start, &bytes).unwrap(), want);
    }
    for start in [MAX_JOBS - im.jobs() + 1, MAX_JOBS, u32::MAX] {
        assert_eq!(im.model_after(&stock, start, &bytes), Err(Error::Request));
    }
}

#[test]
fn paired_commands_cover_last_ordinal_and_odd_filler() {
    let hw = plan(queue());
    let img = ImagePlan::new(513, 8, 1, 513, Angle::Ccw90).unwrap();
    let input = pattern(img.input_bytes());
    assert_eq!(img.jobs(), 2);
    let mut n = MAX_JOBS - img.jobs();
    let out = img
        .apply(&input, n, |planes, buffers| -> Result<_> {
            n += 1;
            hw.oriented_table(n, planes)?;
            if n == MAX_JOBS {
                assert_eq!((planes[1].width, planes[1].height), (8, 8));
                assert_eq!(buffers[1], &[0; 64]);
            }
            Ok([
                hw.oriented_reference(0, planes[0], buffers[0])?,
                hw.oriented_reference(1, planes[1], buffers[1])?,
            ])
        })
        .unwrap();
    assert_eq!(n, MAX_JOBS);
    assert_eq!(out, expected(&img, &input, 513, 1, Angle::Ccw90));
}

#[test]
fn partial_image_never_escapes_on_late_failure_or_wrong_readback_size() {
    let hw = plan(queue());
    let img = ImagePlan::new(257, 121, 3, 776, Angle::HalfTurn).unwrap();
    let input = pattern(img.input_bytes());
    for failure in 1..=img.jobs() {
        for mode in 0..=2 {
            let mut issued = 0;
            let result = img.apply(&input, 0, |planes, s| -> Result<_> {
                issued += 1;
                let mut out = [
                    hw.oriented_reference(0, planes[0], s[0])?,
                    hw.oriented_reference(1, planes[1], s[1])?,
                ];
                if issued == failure {
                    match mode {
                        0 => return Err(Error::Completion),
                        1 => {
                            out[0].pop();
                        }
                        _ => out[1].push(0),
                    }
                }
                Ok(out)
            });
            assert_eq!(
                result,
                Err(if mode == 0 {
                    Error::Completion
                } else {
                    Error::Readback
                })
            );
            assert_eq!(issued, failure);
        }
    }
}

#[test]
fn multi_byte_split_tile_boundaries_and_borrowed_placement_failures() {
    let hw = plan(queue());
    // Cover bpp = 1, 2, 3, 4, 5, 7, 13, 269 across multi-tile boundaries where
    // 256-byte cuts split pixels at every remainder and include padded rows.
    for (w, h, bpp, pad) in [
        (257, 121, 1, 3),
        (129, 121, 2, 5),
        (255, 119, 2, 1),
        (86, 121, 3, 7),
        (171, 121, 3, 2),
        (257, 17, 3, 11),
        (65, 121, 4, 9),
        (131, 19, 4, 3),
        (103, 25, 5, 4),
        (75, 19, 7, 6),
        (41, 13, 13, 2),
        (3, 9, 269, 17),
    ] {
        let stride = w * bpp + pad;
        let input = pattern(stride * (h - 1) + w * bpp);
        for angle in ANGLES {
            let img = ImagePlan::new(w, h, bpp, stride, angle).unwrap();
            let want = expected(&img, &input, stride, bpp, angle);
            assert_eq!(img.model(&hw, &input).unwrap(), want);
            // Short input rejects before any job executes.
            assert_eq!(
                img.apply_borrowed(&input[..input.len() - 1], 0, |_, _, _| {
                    panic!("short input must fail closed before submit")
                }),
                Err(Error::Request)
            );
        }
    }

    // Adversarial apply_borrowed callbacks: omitted placement, duplicate
    // placement, wrong slice length on filler or live tile, and mid-image errors.
    let img = ImagePlan::new(171, 121, 3, 171 * 3 + 5, Angle::HalfTurn).unwrap();
    let input = pattern(img.input_bytes());
    let mut calls = 0u32;
    assert_eq!(
        img.apply_borrowed(&input, 0, |_, _, _| -> Result<()> {
            calls += 1;
            Ok(())
        }),
        Err(Error::Readback)
    );
    assert_eq!(calls, 1);

    let mut calls = 0u32;
    assert_eq!(
        img.apply_borrowed(&input, 0, |planes, bufs, place| -> Result<()> {
            calls += 1;
            let a = hw.oriented_reference(0, planes[0], bufs[0])?;
            let b = hw.oriented_reference(1, planes[1], bufs[1])?;
            place([&a, &b])?;
            place([&a, &b])
        }),
        Err(Error::Readback)
    );
    assert_eq!(calls, 1);

    // Odd-tail filler size mismatch must still fail closed.
    let odd = ImagePlan::new(257, 1, 1, 257, Angle::Cw90).unwrap();
    assert_eq!(odd.jobs(), 1);
    let odd_in = pattern(odd.input_bytes());
    assert_eq!(
        odd.apply_borrowed(&odd_in, 0, |planes, bufs, place| -> Result<()> {
            let a = hw.oriented_reference(0, planes[0], bufs[0])?;
            let mut b = hw.oriented_reference(1, planes[1], bufs[1])?;
            b.pop();
            place([&a, &b])
        }),
        Err(Error::Readback)
    );
}
