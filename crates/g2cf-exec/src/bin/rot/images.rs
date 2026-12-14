// SPDX-License-Identifier: MIT OR Apache-2.0
//! Check the complete assembled image, independent of the per-job verifier.
use super::{Arena, Counters, Plan, Result};
use g2cf_exec::rot::{Angle, ImagePlan, Orientation};

#[derive(Default)]
struct Counts {
    images: u32,
    jobs: u32,
    bytes: u64,
}

impl Counts {
    fn report(&self, mode: &str) {
        println!(
            "ROT {mode} PASS  {} images  {} paired jobs  {} exact image bytes",
            self.images, self.jobs, self.bytes
        );
    }
}

#[derive(Clone, Copy)]
pub(super) enum Suite {
    TwoPass,
    Rotations,
    All,
}

fn sweep(
    suite: Suite,
    mut run: impl FnMut(&ImagePlan, &[u8]) -> Result<Vec<u8>>,
) -> Result<Counts> {
    let mut totals = Counts::default();
    for (width, height, pixel_bytes, padding) in [
        (1, 1, 1, 0),
        (7, 9, 2, 5),
        (86, 121, 3, 1),
        (257, 119, 1, 7),
        (513, 129, 4, 19),
        (641, 479, 3, 5),
        (1920, 1080, 3, 0),
    ] {
        let stride = width * pixel_bytes + padding;
        let mut x = 0x9e37_79b9u32;
        let input: Vec<_> = (0..stride * height - padding)
            .map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                (x >> 24) as u8
            })
            .collect();
        let tags: &[u8] = match suite {
            Suite::All => &[1, 2, 3, 4, 5, 6, 7, 8],
            _ => &[6, 8, 3],
        };
        for &tag in tags {
            let orientation = Orientation::try_from(tag)?;
            let plan = if matches!(suite, Suite::TwoPass) {
                let angle = match tag {
                    6 => Angle::Cw90,
                    8 => Angle::Ccw90,
                    _ => Angle::HalfTurn,
                };
                ImagePlan::new(width, height, pixel_bytes, stride, angle)?
            } else {
                ImagePlan::oriented(width, height, pixel_bytes, stride, orientation)?
            };
            let out = run(&plan, &input)?;
            if out.len() != width * height * pixel_bytes {
                return Err("incorrect rotated image length".into());
            }
            for y in 0..height {
                for x in 0..width {
                    let src = y * stride + x * pixel_bytes;
                    let dst = match orientation {
                        Orientation::Identity => y * width + x,
                        Orientation::MirrorX => y * width + width - x - 1,
                        Orientation::HalfTurn => (height - y - 1) * width + width - x - 1,
                        Orientation::MirrorY => (height - y - 1) * width + x,
                        Orientation::Transpose => x * height + y,
                        Orientation::Cw90 => x * height + height - y - 1,
                        Orientation::Transverse => (width - x - 1) * height + height - y - 1,
                        Orientation::Ccw90 => (width - x - 1) * height + y,
                    } * pixel_bytes;
                    if input[src..src + pixel_bytes] != out[dst..dst + pixel_bytes] {
                        return Err(format!(
                            "incorrect {orientation:?} {width}x{height}x{pixel_bytes} at ({x},{y})"
                        )
                        .into());
                    }
                }
            }
            totals.images += 1;
            totals.jobs += plan.jobs();
            totals.bytes += out.len() as u64;
        }
    }
    Ok(totals)
}

pub(super) fn model(suite: Suite) -> Result<()> {
    let make = match suite {
        Suite::TwoPass => Plan::stock_queue,
        _ => Plan::axes_queue,
    };
    let plan = make(
        Arena::hbm(0x1001_6001_1000_0000, 262144)?.backing(),
        Counters {
            sm_address: 0x1000_007f_fc50_0000,
            first: 512,
            count: 8,
        },
        Arena::hbm(0x1001_6000_5200_0400, 2048)?.backing(),
        3 * 8192 + 1152,
        128,
        1 << 20,
    )?;
    let mut completed = 0;
    let mut slot = 0;
    let counts = sweep(suite, |image, input| {
        let output = image.model_after(&plan, completed, input)?;
        for _ in 0..image.jobs() {
            completed += 1;
            if plan.stock_cg(completed)? != 3 * 8192 + 1152 + slot {
                return Err("unexpected stock ROT completion slot".into());
            }
            slot = (slot + 1) & 127;
        }
        Ok(output)
    })?;
    if counts.jobs != completed {
        return Err("inconsistent image job count".into());
    }
    counts.report("image packet model");
    Ok(())
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) fn live(batched: bool, suite: Suite, axes: bool) -> Result<()> {
    let mut elapsed = std::time::Duration::ZERO;
    let run = |q: &mut super::rot::Queue<'_>| -> Result<Counts> {
        if !batched {
            q.set_transfer_batching(false);
        }
        let before = q.remaining_jobs();
        let image = ImagePlan::new(2, 1, 1, 2, Angle::HalfTurn)?;
        if q.rotate(&image, &[0]).is_ok() || q.remaining_jobs() != before {
            return Err("short image should leave the queue unchanged".into());
        }
        let counts = sweep(suite, |image, input| {
            let start = std::time::Instant::now();
            let output = q.rotate(image, input)?;
            elapsed += start.elapsed();
            Ok(output)
        })?;
        if q.remaining_jobs().checked_add(counts.jobs) != Some(before) {
            return Err("unexpected number of paired jobs".into());
        }
        Ok(counts)
    };
    let counts = if axes {
        super::rot::with_axes_queue(run)?
    } else {
        super::rot::with_queue(run)?
    };
    counts.report("Queue 0 images, clean close");
    println!("ROT Queue::rotate total_ns={}", elapsed.as_nanos());
    Ok(())
}
