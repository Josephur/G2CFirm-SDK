// SPDX-License-Identifier: MIT OR Apache-2.0
//! The same mixed-orientation pairs drive the offline vectors and live check.
use super::{Arena, BLOCK, Counters, MAX_HEIGHT, MAX_WIDTH, Plan, Result, Write};
use g2cf_exec::rot::{Orientation, OrientedPlane};

fn pairs(
    single: bool,
    mut submit: impl FnMut(u32, [OrientedPlane; 2], [&[u8]; 2]) -> Result<()>,
) -> Result<(u32, u64)> {
    let turns = [
        Orientation::HalfTurn,
        Orientation::MirrorY,
        Orientation::Identity,
        Orientation::MirrorX,
        Orientation::Cw90,
        Orientation::Ccw90,
        Orientation::Transpose,
        Orientation::Transverse,
    ];
    let mut jobs = 0;
    let mut pixels = 0;
    let mut state = 0xe486_e107u32;
    for w in (BLOCK..=MAX_WIDTH).step_by(BLOCK as usize) {
        for h in (BLOCK..=MAX_HEIGHT).step_by(BLOCK as usize) {
            if single && (w, h) != (128, 64) {
                continue;
            }
            for (index, &turn) in turns.iter().enumerate() {
                for padded in [false, true] {
                    let build = |t: Orientation, reverse: bool| {
                        // Separate lane halves with enough space for a pitched
                        // 256-byte source and the additional guarded row.
                        let (src, dst) = if reverse { (66048, 128) } else { (512, 65536) };
                        let mut p = OrientedPlane::oriented(w, h, src, dst, t);
                        if padded {
                            p.src_stride = (w + 1).next_multiple_of(128);
                            p.dst_stride = (p.output_width() + 1).next_multiple_of(128);
                        }
                        p
                    };
                    let planes = [
                        build(turn, padded),
                        build(turns[(index + 1) % turns.len()], !padded),
                    ];
                    let mut generate = || -> Vec<u8> {
                        (0..w * h)
                            .map(|_| {
                                state ^= state << 13;
                                state ^= state >> 17;
                                state ^= state << 5;
                                state as u8
                            })
                            .collect()
                    };
                    let (a, b) = (generate(), generate());
                    jobs += 1;
                    submit(jobs, planes, [&a, &b])?;
                    pixels += u64::from(2 * w * h);
                    if single {
                        return Ok((jobs, pixels));
                    }
                }
            }
        }
    }
    Ok((jobs, pixels))
}

pub(super) fn audit(mut out: Option<&mut dyn Write>) -> Result<()> {
    let plan = Plan::axes_queue(
        Arena::hbm(0x1001_6001_1000_0000, 262144)?.backing(),
        Counters {
            sm_address: 0x1000_007f_fc50_0000,
            first: 512,
            count: 2,
        },
        Arena::hbm(0x1001_6000_5000_1000, 2048)?.backing(),
        3 * 8192 + 1152,
        128,
        1 << 20,
    )?;
    let (jobs, pixels) = pairs(false, |n, planes, inputs| {
        let page = plan.oriented_table(n, planes)?;
        if plan.stock_cg(n)? != 3 * 8192 + 1152 + (n - 1) % 128 {
            return Err("ROT axes completion slot".into());
        }
        for (rank, (plane, input)) in planes.into_iter().zip(inputs).enumerate() {
            let rank = rank as u32;
            let req = plan.oriented_request(rank, n, plane)?;
            let packet = plan.oriented_packet(rank, n, plane)?;
            let expect = plan.oriented_reference(rank, plane, input)?;
            if plan.oriented_model(rank, plane, input, &packet)? != expect {
                return Err("ROT orientation model mismatch".into());
            }
            if let Some(w) = out.as_deref_mut() {
                for word in plan
                    .binding(rank)?
                    .words()
                    .iter()
                    .chain(&req.words())
                    .chain(&packet)
                    .chain(&page)
                {
                    w.write_all(&word.to_le_bytes())?;
                }
            }
        }
        Ok(())
    })?;
    if let Some(w) = out {
        w.flush()?;
    }
    println!("ROT axes offline PASS  {jobs} paired jobs  {pixels} exact pixels  no device opened");
    Ok(())
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) fn live(single: bool) -> Result<()> {
    let (jobs, pixels) = super::rot::with_axes_queue(|q| {
        let before = q.remaining_jobs();
        let counts = pairs(single, |n, planes, inputs| {
            if n == 1 {
                let mut bad = planes;
                bad[0].src = 128;
                if q.submit_oriented(bad, inputs).is_ok() || q.remaining_jobs() != before {
                    return Err("reverse row guard required before publication".into());
                }
            }
            let result = q.submit_oriented(planes, inputs)?;
            if result.ordinal != n {
                return Err("ROT axes ordinal".into());
            }
            // Third check on the extracted rows, independent of Q21 decoding
            // and of the internal CPU oracle used to verify the whole lane.
            for ((plane, input), output) in planes.into_iter().zip(inputs).zip(result.outputs) {
                let (w, h) = (plane.width, plane.height);
                if output.len() != input.len() {
                    return Err("ROT axes output size".into());
                }
                for y in 0..h {
                    for x in 0..w {
                        let offset = match plane.turn {
                            Orientation::Identity => y * w + x,
                            Orientation::MirrorX => y * w + w - 1 - x,
                            Orientation::HalfTurn => w * h - 1 - (y * w + x),
                            Orientation::MirrorY => (h - 1 - y) * w + x,
                            Orientation::Transpose => x * h + y,
                            Orientation::Cw90 => x * h + h - 1 - y,
                            Orientation::Transverse => w * h - 1 - (x * h + y),
                            Orientation::Ccw90 => (w - 1 - x) * h + y,
                        };
                        if output[offset as usize] != input[(y * w + x) as usize] {
                            return Err(format!(
                                "ROT extracted output mismatch at job {n} ({x},{y})"
                            )
                            .into());
                        }
                    }
                }
            }
            Ok(())
        })?;
        if q.remaining_jobs() + counts.0 != before {
            return Err("ROT axes job count".into());
        }
        Ok(counts)
    })?;
    println!("ROT axes Queue 0 PASS  {jobs} paired jobs  {pixels} exact pixels  clean close");
    Ok(())
}
