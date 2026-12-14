// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checked Gaudi 2 PDMA device-to-device user-data commands. See
//! upstream PDMA_CAPTURE.md for the scheduler, stream and fill evidence.
use super::capture::Error;
use crate::packets::{Ccb, Completion, Direction, Transfer};
use g2cf_proto::pdma::{self as p, PdmaWindow, QueueTransfer};

/// One nonempty HBM destination. Offsets are bytes within the owned window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub src: u32,
    pub dst: u32,
    pub bytes: u32,
}

/// A fill is a uniform byte replicated through both 32-bit source words.
/// Its regions must have zero source offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    Copy,
    Fill(u8),
}

pub(crate) const INDEX: u32 = 12;
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
pub(crate) const FIRST: u32 = 6196;
const HOST_W0: u32 = 8 | (p::GROUP_RX << 5) | 0x600;

pub(crate) fn records(
    hbm: PdmaWindow,
    op: Operation,
    regions: &[Region],
) -> Result<Vec<QueueTransfer>, Error> {
    if !hbm.valid(p::WIN_HBM)
        || hbm.alignment < 128
        || !(1..=p::MAX_BATCH_COUNT).contains(&regions.len())
    {
        return Err(Error::Bounds);
    }
    let mut out = Vec::with_capacity(regions.len());
    for r in regions {
        let dst = hbm.base + u64::from(r.dst);
        let src = match op {
            Operation::Copy => {
                let src = hbm.base + u64::from(r.src);
                if !hbm.contains(src, r.bytes) {
                    return Err(Error::Bounds);
                }
                src
            }
            Operation::Fill(v) if r.src == 0 => u64::from_le_bytes([v; 8]),
            _ => return Err(Error::Invalid),
        };
        let x = QueueTransfer::new(src, dst, r.bytes);
        if !hbm.contains(dst, r.bytes) || x.words().contains(&p::DCCM_QUEUE_POISON) {
            return Err(Error::Bounds);
        }
        out.push(x);
    }
    for (i, x) in out.iter().enumerate() {
        for (j, y) in out.iter().enumerate() {
            let hits = |a| {
                a < x.dst() + u64::from(x.transfer_size) && x.dst() < a + u64::from(y.transfer_size)
            };
            if i != j && hits(y.dst()) || op == Operation::Copy && hits(y.src()) {
                return Err(Error::Bounds);
            }
        }
    }
    Ok(out)
}

/// Tier B sched_arc_cmd_pdma_batch_transfer_t. An independent Ccb::pdma
/// serialization must agree for every ordinary copy, including fetch NOPs.
/// Fill is a literal, never sent through the generic physical-address path.
pub(crate) fn scheduler(
    pi: u32,
    hbm: PdmaWindow,
    op: Operation,
    regions: &[Region],
) -> Result<Vec<u32>, Error> {
    let x = records(hbm, op, regions)?;
    let mut ccb = Ccb::new(pi, 256, 1).map_err(|_| Error::Invalid)?;
    let w1 = ((x.len() as u32) << 18) | (2 << 4) | (u32::from(op != Operation::Copy) << 21);
    let remaining = 64 - (pi as usize / 4) % 64;
    let mut words = Vec::new();
    if 4 + 5 * x.len() > remaining {
        words.resize(remaining, 0);
        words[0] = 5 | ((remaining as u32 - 1) << 5);
    }
    words.extend([HOST_W0, w1, 0, INDEX]);
    words.extend(x.iter().flat_map(|t| t.words()));
    if op == Operation::Copy {
        let transfers: Vec<_> = x
            .iter()
            .map(|t| Transfer {
                src: t.src(),
                dst: t.dst(),
                bytes: t.transfer_size,
            })
            .collect();
        ccb.pdma(
            Direction::DeviceToDevice,
            Completion {
                index: INDEX,
                tdr: true,
                force_order_inc: 1,
            },
            &transfers,
        )
        .map_err(|_| Error::Invalid)?;
        if ccb.finish().map_err(|_| Error::Invalid)? != words {
            return Err(Error::Invalid);
        }
    }
    Ok(words)
}

#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
mod probe;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use probe::{SIZE, fixture, probe_words, verify_probe};
