// SPDX-License-Identifier: MIT OR Apache-2.0
//! Stage both lanes and the guarded table page in a single host buffer.

use super::*;
use crate::packets::{Direction, Transfer};

const TOTAL: usize = DATA + PAGE;
const _: () = assert!(TOTAL as u64 <= STAGING && DATA.is_multiple_of(128));

fn transfers(
    data: Span,
    table: Span,
    host: u64,
    capacity: u64,
    upload: bool,
) -> Result<[Transfer; 2]> {
    if data.bytes() != DATA as u64
        || table.bytes() != PAGE as u64
        || data.overlaps(table)
        || capacity < TOTAL as u64
        || host.checked_add(TOTAL as u64).is_none()
    {
        return Err("invalid ROT batch layout".into());
    }
    Ok(
        [(data, host), (table, host + DATA as u64)].map(|(device, staging)| {
            let (src, dst) = if upload {
                (staging, device.address())
            } else {
                (device.address(), staging)
            };
            Transfer {
                src,
                dst,
                bytes: device.bytes() as u32,
            }
        }),
    )
}

// This path accepts no caller-supplied spans. Both complete allocations
// belong to this session. The second transfer starts on a fresh cache line.
fn copy(s: &mut Session, n: u32, input: Option<(&[u8], &[u8; PAGE])>, batched: bool) -> Result<()> {
    let pair = transfers(
        s.hbm,
        s.shared_span()?,
        s.staging.info.device_address,
        s.staging.bytes,
        input.is_some(),
    )?;
    let host = s.staging.info.host_address.cast::<u8>();
    let (port, direction, stage) = if let Some((lanes, table)) = input {
        if lanes.len() != DATA {
            return Err("incomplete ROT lanes".into());
        }
        // SAFETY: the exclusive, drained staging allocation covers TOTAL
        // bytes. Neither input is borrowed from staging.
        unsafe {
            std::ptr::copy_nonoverlapping(lanes.as_ptr(), host, DATA);
            std::ptr::copy_nonoverlapping(table.as_ptr(), host.add(DATA), PAGE);
        }
        (&mut s.tx, Direction::HostToDevice, "upload")
    } else {
        // SAFETY: the same checked allocation is idle. Poison both ranges
        // so stale bytes from an upload cannot satisfy the readback.
        unsafe { std::ptr::write_bytes(host, 0xd3, TOTAL) };
        (&mut s.rx, Direction::DeviceToHost, "download")
    };
    // The caller admitted the entire job, including both download phases.
    // The diagnostic control waits after each range. No staging byte is
    // borrowed until every transfer in this phase has retired.
    for transfers in pair.chunks(if batched { 2 } else { 1 }) {
        let target = port
            .state
            .current_value
            .checked_add(1)
            .ok_or("ROT transfer CG wrap")?;
        let mut ccb = port.builder()?;
        ccb.pdma(direction, port.completion(), transfers)?;

        let pending = Retention::arm(stage, n);
        let result = port.submit(&s.dev, ccb, 1);
        if port.state.current_value == target {
            pending.proved();
        }
        result?;
    }
    Ok(())
}

pub(super) fn upload(
    s: &mut Session,
    n: u32,
    lanes: &[u8],
    page: &[u8; PAGE],
    batched: bool,
) -> Result<()> {
    copy(s, n, Some((lanes, page)), batched)
}

pub(super) fn download(s: &mut Session, n: u32, batched: bool) -> Result<(&[u8], &[u8])> {
    copy(s, n, None, batched)?;
    // SAFETY: copy checked TOTAL, initialized the range and observed an
    // exact completion and CPU fence. Borrow s until inspection ends.
    let host = s.staging.info.host_address.cast::<u8>();
    Ok(unsafe { std::slice::from_raw_parts(host, TOTAL) }.split_at(DATA))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_spans_share_one_checked_staging_range() {
        let host = 0xfff0_1000_ffff_0000;
        let device = Arena::hbm(0x1001_6001_1000_0000, TOTAL as u64)
            .unwrap()
            .backing();
        let data = device.subspan(0, DATA as u64).unwrap();
        let page = device.subspan(DATA as u64, PAGE as u64).unwrap();
        let full = TOTAL as u64;
        let up = transfers(data, page, host, full, true).unwrap();
        let down = transfers(data, page, host, full, false).unwrap();
        for i in 0..2 {
            assert_eq!(up[i].src, [host, host + DATA as u64][i]);
            assert_eq!(up[i].dst, [data, page][i].address());
            assert_eq!(up[i].bytes, [DATA, PAGE][i] as u32);
            assert_eq!(
                (up[i].src, up[i].dst, up[i].bytes),
                (down[i].dst, down[i].src, down[i].bytes)
            );
        }
        for upload in [true, false] {
            assert!(transfers(data, page, host, full - 1, upload).is_err());
            assert!(transfers(data, page, u64::MAX - DATA as u64, full, upload).is_err());
            assert!(transfers(page, data, host, full, upload).is_err());
            let alias = device.subspan(DATA as u64 - 1, PAGE as u64).unwrap();
            assert!(transfers(data, alias, host, full, upload).is_err());
        }
    }
}
