// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline Gaudi 2 rotation plans. No device calls or implicit image selection.
//!
//! The owner must hold the complete arena, a dedicated pair of short SM2
//! counters initially at zero and both workers for the full execution.
//! Capture the live binary and shared AUX apertures before binding. A plan
//! cannot establish physical ownership or authorize a hardware run.

use crate::arena::Span;
use crate::packets::Completion;
use g2cf_proto::arc_engine::{CPU_ID_MAX, ENGINE_ARC_HBM_IMAGE_SIZE};
use g2cf_proto::rot::*;
use std::fmt;

mod axes;
mod encode;
mod image;
mod oracle;

pub use axes::{Orientation, OrientedPlane};
pub use image::{Angle, ImagePlan};

// SCAL createCoreConfigQmanProgram uses the physical CPU ID as the
// 256 KiB image index. The shared pool may start in the same aperture.
const IMAGE_END: u32 = 0x5000_0000 + CPU_ID_MAX * ENGINE_ARC_HBM_IMAGE_SIZE;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Image,
    Ownership,
    Binding,
    Request,
    Program,
    Completion,
    Readback,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Image => "unverified ROT container, image tag or digest",
            Self::Ownership => "invalid ROT arena or synchronization grant",
            Self::Binding => "invalid ROT worker binding or rank",
            Self::Request => "invalid ROT image, sequence or guarded extent",
            Self::Program => "noncanonical ROT packet or coordinate",
            Self::Completion => "ROT completion, fault or ownership mismatch",
            Self::Readback => "ROT byte or guard mismatch",
        })
    }
}
impl std::error::Error for Error {}
type Result<T> = std::result::Result<T, Error>;

/// SHA-256 of the GCC 16.2 image required by the offline and live checks.
pub const OFFLINE_SHA256: [u8; 32] = [
    0x8d, 0xf0, 0xb4, 0xfe, 0x5b, 0x0c, 0x35, 0xc1, 0x99, 0x47, 0xd2, 0xf4, 0x17, 0xe0, 0xca, 0x9b,
    0x9b, 0xaf, 0x51, 0xaa, 0xd0, 0xaf, 0xfa, 0xbb, 0x1c, 0x9c, 0x2b, 0x8d, 0x32, 0x20, 0x68, 0x97,
];
/// Separate, opt-in stock Queue 0 image. Its live checks require CAPS_STOCK.
pub const QUEUE_SHA256: [u8; 32] = [
    0x32, 0xa5, 0x93, 0xb1, 0xdf, 0x5b, 0x8c, 0x3c, 0x5a, 0xd1, 0x4e, 0xe9, 0x3c, 0x47, 0x18, 0x62,
    0x41, 0xd9, 0x21, 0x6b, 0x4a, 0x59, 0xb2, 0x26, 0xea, 0xbf, 0x64, 0xbe, 0x50, 0x34, 0x40, 0xfb,
];
/// Stock Queue 0 worker with all eight image orientations.
pub const AXES_SHA256: [u8; 32] = [
    0x3b, 0x31, 0x0a, 0xc5, 0xc7, 0x2b, 0x94, 0x3b, 0x5c, 0x5a, 0x31, 0xb4, 0x3d, 0x2b, 0x2e, 0x60,
    0xce, 0xaf, 0x07, 0x71, 0x39, 0x5a, 0x9f, 0x62, 0x72, 0x10, 0x9c, 0x4f, 0xae, 0x49, 0x70, 0xd2,
];
pub const IMAGE_BYTES: usize = 0x2c + 0x8000 + 0x40000;

/// Check exact identity, mirrored metadata and role before considering an
/// isolated trial. The owner must also bind the bytes actually loaded.
pub fn check_image(bytes: &[u8]) -> Result<()> {
    check_container(bytes, CAPS, OFFLINE_SHA256)
}

/// Require the exact stock scheduler Queue 0 worker. A direct-profile
/// container with the same ABI version cannot pass this check.
pub fn check_queue_image(bytes: &[u8]) -> Result<()> {
    check_container(bytes, CAPS_STOCK, QUEUE_SHA256)
}

/// Require the Queue 0 worker with the additional axis transforms.
pub fn check_axes_image(bytes: &[u8]) -> Result<()> {
    check_container(bytes, CAPS_AXES, AXES_SHA256)
}

fn check_container(bytes: &[u8], caps: u32, sha: [u8; 32]) -> Result<()> {
    use g2cf_proto::arc_engine::{ArcContainerHeader, ArcImageKind};
    let header = ArcContainerHeader::parse(bytes).map_err(|_| Error::Image)?;
    if bytes.len() != IMAGE_BYTES
        || header != ArcContainerHeader::new(ArcImageKind::Engine, 0x8000, 0x40000)
    {
        return Err(Error::Image);
    }
    let (dccm, hbm) = header.validate_sections(bytes).map_err(|_| Error::Image)?;
    let tag = [MAGIC, ABI, caps, CTRL_OFFSET].map(u32::to_le_bytes);
    if dccm.iter().any(|&v| v != 0)
        || hbm[..4] != 0x4000_0100u32.to_le_bytes()
        || hbm[0x80..0x90] != *tag.as_flattened()
        || hbm[0x38000..0x3802c] != bytes[..0x2c]
        || g2cf_proto::crypto::sha256(bytes) != sha
    {
        return Err(Error::Image);
    }
    Ok(())
}

/// One plane in a rank's lane, with byte offsets relative to that lane.
/// Each byte stride is dense or a larger multiple of 128. There are
/// `width` rows of `height` bytes for a quarter turn. [OrientedPlane]
/// also supports transforms that preserve the input dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plane<T = Turn> {
    pub width: u32,
    pub height: u32,
    pub src: u32,
    pub dst: u32,
    pub src_stride: u32,
    pub dst_stride: u32,
    pub turn: T,
}

impl Plane {
    /// Use tightly packed row-major storage on both sides.
    #[must_use]
    pub const fn dense(width: u32, height: u32, src: u32, dst: u32, turn: Turn) -> Self {
        Self {
            width,
            height,
            src,
            dst,
            src_stride: width,
            dst_stride: height,
            turn,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    Clockwise,
    CounterClockwise,
}

/// From an exclusive SCAL short-SOB pool. `first` is relative to the SM.
/// Neither monitor allocation nor a host-written completion is needed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Counters {
    pub sm_address: u64,
    pub first: u32,
    pub count: u32,
}

#[derive(Clone, Copy, Debug)]
pub enum Path {
    Direct,
    /// One 2 KiB hbm_shared span and the selected SCAL compute completion
    /// group's global short-SOB range. No other scheduler may use this grant.
    Queue {
        table: Span,
        cg_base: u32,
        cg_count: u32,
    },
}

/// Read-only measurements from a worker before publishing either grant.
/// `aux` is HBM0 low and high, HBM1 low and high, HBM1 offset and
/// scratchpad 1. `config` contains all 252 bytes of the SCAL engine config.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Boot {
    pub aux: [u32; 6],
    pub config: [u32; 63],
    pub ready: Ctrl,
}

impl Boot {
    /// Decode the fixed boot snapshot at `BOOT_OFFSET`. Only read after
    /// observing `STATE_READY` and a stable control header. Check both
    /// workers with [Plan::check_boot] before publishing either binding.
    pub fn decode(ready: Ctrl, words: [u32; BOOT_WORDS]) -> Result<Self> {
        Self::decode_with(ready, words, CAPS)
    }

    /// Decode the distinct stock scheduler worker only.
    pub fn decode_stock(ready: Ctrl, words: [u32; BOOT_WORDS]) -> Result<Self> {
        Self::decode_with(ready, words, CAPS_STOCK)
    }

    /// Decode the eight-orientation worker's boot record only.
    pub fn decode_axes(ready: Ctrl, words: [u32; BOOT_WORDS]) -> Result<Self> {
        Self::decode_with(ready, words, CAPS_AXES)
    }

    fn decode_with(ready: Ctrl, words: [u32; BOOT_WORDS], caps: u32) -> Result<Self> {
        let record = BootRecord::from_words(words);
        if record.magic != MAGIC
            || record.abi != ABI
            || record.rank >= RANKS
            || record.rank != ready.rank
            || ready.magic != MAGIC
            || ready.abi != ABI
            || ready.caps != caps
            || ready.state != STATE_READY
            || ready.fault != 0
            || ready.arc != ARC_BASE + record.rank
        {
            return Err(Error::Binding);
        }
        Ok(Self {
            aux: record.aux,
            config: record.config,
            ready,
        })
    }
}

/// Two workers sharing a single owner. A separate request may be published
/// per rank in direct mode. Queue mode always dispatches both ranks.
#[derive(Clone, Debug)]
pub struct Plan {
    owners: [Binding; 2],
    caps: u32,
}

impl Plan {
    pub fn new(data: Span, counters: Counters, path: Path, poll_budget: u32) -> Result<Self> {
        if !data.bytes().is_multiple_of(2)
            || counters.sm_address != 0x1000_007f_fc50_0000
            || counters.first < 334
            || counters.count < RANKS
            || counters
                .first
                .checked_add(counters.count)
                .is_none_or(|end| end > 8192)
        {
            return Err(Error::Ownership);
        }
        let lane_bytes = u32::try_from(data.bytes() / 2).map_err(|_| Error::Ownership)?;
        let (mode, table, cg_base, cg_count) = match path {
            Path::Direct => (MODE_DIRECT, 0, 0, 0),
            Path::Queue {
                table,
                cg_base,
                cg_count,
            } => {
                let shared_slot = table.address() >> 28;
                if table.bytes() != u64::from(TABLE_BYTES)
                    || (data.address() >> 28..=(data.address() + data.bytes() - 1) >> 28)
                        .contains(&shared_slot)
                {
                    return Err(Error::Ownership);
                }
                (MODE_QUEUE, table.address(), cg_base, cg_count)
            }
        };
        let owners = std::array::from_fn(|i| Binding {
            magic: MAGIC,
            abi: ABI,
            mode,
            rank: i as u32,
            pool_lo: data.address() as u32,
            pool_hi: (data.address() >> 32) as u32,
            lane_bytes,
            sob_base: 2 * 8192 + counters.first,
            table_lo: table as u32,
            table_hi: (table >> 32) as u32,
            cg_base,
            cg_count,
            poll_budget,
            reserved: [0; 3],
        });
        if owners.iter().enumerate().any(|(i, b)| !b.valid(i as u32)) {
            return Err(Error::Binding);
        }
        Ok(Self { owners, caps: CAPS })
    }

    /// Construct the opt-in stock scheduler profile. Each job requires
    /// the sole producer of a freshly bound, force-ordered compute CG.
    /// Do not reuse the table before the exact CG and both workers retire.
    pub fn stock_queue(
        data: Span,
        counters: Counters,
        table: Span,
        cg_base: u32,
        cg_count: u32,
        poll_budget: u32,
    ) -> Result<Self> {
        let path = Path::Queue {
            table,
            cg_base,
            cg_count,
        };
        let mut plan = Self::new(data, counters, path, poll_budget)?;
        plan.caps = CAPS_STOCK;
        Ok(plan)
    }

    /// Bind the eight-orientation worker. All scheduler, counter and
    /// memory requirements of [Self::stock_queue] apply.
    pub fn axes_queue(
        data: Span,
        counters: Counters,
        table: Span,
        cg_base: u32,
        cg_count: u32,
        poll_budget: u32,
    ) -> Result<Self> {
        let mut plan = Self::stock_queue(data, counters, table, cg_base, cg_count, poll_budget)?;
        plan.caps = CAPS_AXES;
        Ok(plan)
    }

    fn stock(&self) -> bool {
        matches!(self.caps, CAPS_STOCK | CAPS_AXES)
    }

    /// The expected global SOB for one stock job. The caller must verify
    /// that its actual completion group started empty and advanced once
    /// for every previously retired pair on this exclusive stream.
    pub fn stock_cg(&self, ordinal: u32) -> Result<u32> {
        let b = self.owners[0];
        if !self.stock() || !(1..=MAX_JOBS).contains(&ordinal) {
            return Err(Error::Completion);
        }
        Ok(b.cg_base + (ordinal - 1) % b.cg_count)
    }

    /// Check full 256 MiB windows reconstructed from the live AUX MSB/LSB
    /// pair. Require HBM1_OFFSET=0 separately when collecting the windows.
    pub fn check_windows(&self, binary: u64, shared: u64) -> Result<()> {
        let b = self.owners[0];
        let data_slots = b.pool() >> 28..=(b.pool() + 2 * u64::from(b.lane_bytes) - 1) >> 28;
        if shared as u32 != 0x5000_0000
            || (binary == shared && b.mode == MODE_QUEUE && b.table_lo < IMAGE_END)
            || [binary, shared].iter().any(|&base| {
                base >> 40 != 0x0010_0160
                    || base & 0x0fff_ffff != 0
                    || data_slots.contains(&(base >> 28))
            })
            || (b.mode == MODE_QUEUE && b.table() >> 28 != shared >> 28)
        {
            return Err(Error::Ownership);
        }
        Ok(())
    }

    /// Check both SCAL configuration records, live maps, image control
    /// words and private counter baselines as one preflight. The owner must
    /// still verify the actual image and the underlying SCAL allocations.
    pub fn check_boot(&self, workers: &[Boot; 2], counters: [u32; 2]) -> Result<()> {
        let b = self.owners[0];
        let a = workers[0].aux;
        let other = workers[1].aux;
        if counters != [0; 2]
            || a[..5] != other[..5]
            || a[0] > 15
            || a[2] != 5
            || a[4] != 0
            || a[5].abs_diff(other[5]) < 252
            || workers[0].config[9] != workers[1].config[9]
        {
            return Err(Error::Ownership);
        }
        let window = |slot: u32, hi: u32| (u64::from(hi) << 32) | (u64::from(slot) << 28);
        self.check_windows(window(a[0], a[1]), window(a[2], a[3]))?;
        for (rank, worker) in workers.iter().enumerate() {
            let cfg = &worker.config;
            let src = worker.aux[5];
            if src & 0xf000_0003 != 0x5000_0000
                || (a[0] == 5 && a[1] == a[3] && src < IMAGE_END)
                || src > 0x6000_0000 - 252
                || (b.mode == MODE_QUEUE
                    && src < b.table_lo + TABLE_BYTES
                    && src + 252 > b.table_lo)
                || cfg[..2] != [0x1a, 3 * 8192 + 2048]
                || cfg[8] != 1
                || !(2 * 8192..=2 * 8192 + 52).contains(&cfg[9])
                || cfg[17] != RANKS
                || cfg[19..22] != [rank as u32, RANKS, 3 * 8192 + 1024]
                || cfg[23] != 384
            {
                return Err(Error::Ownership);
            }
            let expected = Ctrl {
                magic: MAGIC,
                abi: ABI,
                caps: self.caps,
                state: STATE_READY,
                arc: ARC_BASE + rank as u32,
                rank: rank as u32,
                heartbeat: worker.ready.heartbeat,
                ..Default::default()
            };
            if worker.ready != expected {
                return Err(Error::Binding);
            }
        }
        Ok(())
    }

    /// Write all words at BIND_OFFSET on the corresponding worker, then
    /// publish control seq 1. The binding is immutable until reset.
    pub fn binding(&self, rank: u32) -> Result<Binding> {
        self.owners
            .get(rank as usize)
            .copied()
            .ok_or(Error::Binding)
    }

    /// Require a clean, acknowledged binding on each worker before the
    /// first request or queue entry. Re-read the private counter separately.
    pub fn check_bound(&self, rank: u32, c: &Ctrl, sob_readback: u32) -> Result<()> {
        let b = self.binding(rank)?;
        let expected = Ctrl {
            magic: MAGIC,
            abi: ABI,
            caps: self.caps,
            state: STATE_BOUND,
            arc: ARC_BASE + rank,
            rank,
            heartbeat: c.heartbeat,
            seq: 1,
            ack: 1,
            mode: b.mode,
            sob: b.sob_base + rank,
            ..Default::default()
        };
        if *c != expected || sob_readback != 0 {
            return Err(Error::Binding);
        }
        Ok(())
    }

    /// One-based job ordinal, strictly increasing through MAX_JOBS.
    pub fn request(&self, rank: u32, ordinal: u32, plane: Plane) -> Result<Request> {
        self.oriented_request(rank, ordinal, plane.into())
    }

    /// Validate a plane against this plan's capability and lane assignment.
    pub fn oriented_request(
        &self,
        rank: u32,
        ordinal: u32,
        plane: OrientedPlane,
    ) -> Result<Request> {
        let b = self.binding(rank)?;
        let seq = ordinal.checked_add(1).ok_or(Error::Request)?;
        let request = Request {
            seq,
            rank,
            turn: plane.turn.wire_code(),
            width: plane.width,
            height: plane.height,
            src: plane.src,
            dst: plane.dst,
            src_stride: plane.src_stride,
            dst_stride: plane.dst_stride,
            reserved: [0; 6],
            end_seq: seq,
        };
        let valid = if self.caps == CAPS_AXES {
            request.valid_axes(&b, seq)
        } else {
            request.valid(&b, seq)
        };
        valid.then_some(request).ok_or(Error::Request)
    }

    /// Compare a stable, post-drain terminal snapshot to an independent
    /// read of the rank's short SOB. In Queue mode the caller must also
    /// check the actual scheduler completion-group increment before reuse.
    pub fn check_terminal(
        &self,
        rank: u32,
        ordinal: u32,
        c: &Ctrl,
        sob_readback: u32,
    ) -> Result<()> {
        let b = self.binding(rank)?;
        if !(1..=MAX_JOBS).contains(&ordinal)
            || c.magic != MAGIC
            || c.abi != ABI
            || c.caps != self.caps
            || c.rank != rank
            || c.arc != ARC_BASE + rank
            || c.state != STATE_BOUND
            || c.mode != b.mode
            || c.fault != 0
            || c.ecr | c.eret | c.efa | c.erstatus | c.active != 0
            || c.reserved != [0; 7]
            || c.issued != ordinal
            || c.completed != ordinal
            || c.sob != b.sob_base + rank
            || c.raw != ordinal
            || sob_readback != ordinal
            || c.packet_bytes != PACKET_BYTES
            || c.polls == 0
            || c.polls > b.poll_budget
            || c.seq != c.ack
        {
            return Err(Error::Completion);
        }
        let ok = if b.mode == MODE_DIRECT {
            c.ack == ordinal + 1 && c.queue_words == 0 && c.header == 0 && c.last_cg == 0
        } else {
            c.ack == 1
                && c.queue_words == 13 * ordinal
                && c.header == c.last_cg << 5
                && (!self.stock() || self.stock_cg(ordinal)? == c.last_cg)
                && (b.cg_base..b.cg_base + b.cg_count).contains(&c.last_cg)
        };
        ok.then_some(()).ok_or(Error::Completion)
    }
}
