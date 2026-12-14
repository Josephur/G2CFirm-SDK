// SPDX-License-Identifier: MIT OR Apache-2.0
//! Verify both workers' offline snapshots with bounded memory use.
use super::{Arena, Counters, File, Path as Mode, Plan, Result};
use g2cf_exec::rot::{Boot, Orientation, OrientedPlane};
use g2cf_proto::rot::{Ctrl, MODE_DIRECT, MODE_QUEUE, TABLE_BYTES};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

fn open(path: &Path, size: u64) -> Result<File> {
    let f = File::open(path)?;
    let metadata = f.metadata()?;
    if !metadata.is_file() || metadata.len() != size {
        return Err(format!("expected {size} bytes in {}", path.display()).into());
    }
    Ok(f)
}

fn words<const N: usize>(dir: &Path, name: &str) -> Result<[u32; N]> {
    let mut f = open(&dir.join(name), (4 * N) as u64)?;
    let mut out = [0; N];
    for word in &mut out {
        let mut buf = [0; 4];
        f.read_exact(&mut buf)?;
        *word = u32::from_le_bytes(buf);
    }
    Ok(out)
}

fn pair(lo: u32, hi: u32) -> u64 {
    (u64::from(hi) << 32) | u64::from(lo)
}

fn check_lane(dir: &Path, plan: &Plan, rank: u32, p: OrientedPlane) -> Result<()> {
    let bytes = u64::from(plan.binding(rank)?.lane_bytes);
    let mut before = open(&dir.join(format!("before{rank}.bin")), bytes)?;
    let mut after = open(&dir.join(format!("after{rank}.bin")), bytes)?;
    let packet = words::<122>(dir, &format!("packet{rank}.bin"))?;
    let mut input = vec![0; (p.width * p.height) as usize];
    for (y, row) in input.chunks_exact_mut(p.width as usize).enumerate() {
        before.seek(SeekFrom::Start(
            u64::from(p.src) + y as u64 * u64::from(p.src_stride),
        ))?;
        before.read_exact(row)?;
    }
    let expected = plan.oriented_reference(rank, p, &input)?;
    if (p.turn != Orientation::Identity && expected == input)
        || expected.iter().eq(expected.iter().rev())
    {
        return Err("ambiguous orientation test pattern".into());
    }
    if plan.oriented_model(rank, p, &input, &packet)? != expected {
        return Err("packet and reference disagree".into());
    }
    before.rewind()?;
    let mut old = [0; 8192];
    let mut new = [0; 8192];
    let dst = p.dst as usize;
    let stride = p.dst_stride as usize;
    let row_bytes = p.output_width() as usize;
    let end = dst + (p.output_height() as usize - 1) * stride + row_bytes;
    for base in (0..bytes as usize).step_by(old.len()) {
        let n = old.len().min(bytes as usize - base);
        before.read_exact(&mut old[..n])?;
        after.read_exact(&mut new[..n])?;
        for i in 0..n {
            let pos = base + i;
            if (dst..end).contains(&pos) && (pos - dst) % stride < row_bytes {
                let want = expected[(pos - dst) / stride * row_bytes + (pos - dst) % stride];
                if old[i] != !want || new[i] != want {
                    return Err(
                        format!("rank {rank} bad destination poison or result at {pos}").into(),
                    );
                }
            } else if old[i] != new[i] {
                return Err(
                    format!("rank {rank} changed byte outside destination at {pos}").into(),
                );
            }
        }
    }
    Ok(())
}

pub(super) fn verify(dir: &Path) -> Result<()> {
    let mut digest = [0; 32];
    open(&dir.join("image.sha256.bin"), 32)?.read_exact(&mut digest)?;
    let axes = digest == g2cf_exec::rot::AXES_SHA256;
    let stock_queue = axes || digest == g2cf_exec::rot::QUEUE_SHA256;
    if !stock_queue && digest != g2cf_exec::rot::OFFLINE_SHA256 {
        return Err("unexpected reported image digest".into());
    }
    let b = words::<16>(dir, "binding0.bin")?;
    let data = Arena::hbm(pair(b[4], b[5]), 2 * u64::from(b[6]))?.backing();
    let counters = Counters {
        sm_address: 0x1000_007f_fc50_0000,
        first: b[7].checked_sub(2 * 8192).ok_or("invalid counter")?,
        count: 2,
    };
    let path = match b[2] {
        MODE_DIRECT => Mode::Direct,
        MODE_QUEUE => Mode::Queue {
            table: Arena::hbm(pair(b[8], b[9]), u64::from(TABLE_BYTES))?.backing(),
            cg_base: b[10],
            cg_count: b[11],
        },
        _ => return Err("unsupported mode".into()),
    };
    let plan = match (stock_queue, path) {
        (
            true,
            Mode::Queue {
                table,
                cg_base,
                cg_count,
            },
        ) => {
            let build = if axes {
                Plan::axes_queue
            } else {
                Plan::stock_queue
            };
            build(data, counters, table, cg_base, cg_count, b[12])?
        }
        (true, Mode::Direct) => return Err("stock Queue 0 image in direct mode".into()),
        (false, _) => Plan::new(data, counters, path, b[12])?,
    };
    let sob = words::<4>(dir, "sob.bin")?;
    let decode = if axes {
        Boot::decode_axes
    } else if stock_queue {
        Boot::decode_stock
    } else {
        Boot::decode
    };
    let boot = |rank: u32| -> Result<Boot> {
        Ok(decode(
            Ctrl::from_words(words(dir, &format!("ready{rank}.bin"))?),
            words(dir, &format!("boot{rank}.bin"))?,
        )?)
    };
    plan.check_boot(&[boot(0)?, boot(1)?], words(dir, "baseline.bin")?)?;
    let bound = words::<2>(dir, "bound-sob.bin")?;
    let mut planes = Vec::with_capacity(2);
    let mut previous = None;
    for rank in 0..2 {
        let grant = words::<16>(dir, &format!("binding{rank}.bin"))?;
        if grant != plan.binding(rank)?.words() {
            return Err("owner grant mismatch".into());
        }
        let control = Ctrl::from_words(words(dir, &format!("bound{rank}.bin"))?);
        plan.check_bound(rank, &control, bound[rank as usize])?;
        let r = words::<16>(dir, &format!("request{rank}.bin"))?;
        let p = OrientedPlane {
            width: r[3],
            height: r[4],
            src: r[5],
            dst: r[6],
            src_stride: r[7],
            dst_stride: r[8],
            turn: Orientation::from_wire(r[2])?,
        };
        let ordinal = r[0].checked_sub(1).ok_or("bad generation")?;
        if r != plan.oriented_request(rank, ordinal, p)?.words() {
            return Err("request mismatch".into());
        }
        let c = Ctrl::from_words(words(dir, &format!("ctrl{rank}.bin"))?);
        plan.check_terminal(rank, ordinal, &c, sob[2 + rank as usize])?;
        if sob[rank as usize] != ordinal - 1 || previous.is_some_and(|v| v != (ordinal, c.last_cg))
        {
            return Err("inconsistent paired completion".into());
        }
        previous = Some((ordinal, c.last_cg));
        check_lane(dir, &plan, rank, p)?;
        planes.push(p);
    }
    if b[2] == MODE_QUEUE {
        let cg = words::<4>(dir, "cg.bin")?;
        if pair(cg[0], cg[1]).checked_add(1) != Some(pair(cg[2], cg[3])) {
            return Err("expected one scheduler completion".into());
        }
        let ordinal = previous.ok_or("missing worker")?.0;
        if stock_queue && pair(cg[2], cg[3]) != u64::from(ordinal) {
            return Err("stock Queue 0 requires a fresh exclusive completion group".into());
        }
        if words(dir, "table.bin")? != plan.oriented_table(ordinal, [planes[0], planes[1]])? {
            return Err("queue table mismatch".into());
        }
    }
    println!("ROT capture PASS  2 ranks  exact pixels, packet, guards and counters  offline only");
    Ok(())
}
