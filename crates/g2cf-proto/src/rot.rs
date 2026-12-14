// SPDX-License-Identifier: MIT OR Apache-2.0
//! G2R1 rotation workers on Gaudi 2 ARC 43 and 44.
//!
//! All words are little-endian. The stable sequence protocol and reserved
//! fields match the C11/assembly header `upstream rot_abi.h`.
//! The image is experimental. See `upstream STAGE5_ROT.md` for the stock subset,
//! required owner checks and lifetime rules.

pub const MAGIC: u32 = 0x3152_3247;
pub const ABI: u32 = 1;
pub const CAP_QUEUE: u32 = 1;
pub const CAP_DIRECT: u32 = 2;
pub const CAP_CW90: u32 = 4;
pub const CAP_CCW90: u32 = 8;
pub const CAP_PITCH: u32 = 16;
pub const CAP_BOOT: u32 = 32;
pub const CAPS: u32 = CAP_QUEUE | CAP_DIRECT | CAP_CW90 | CAP_CCW90 | CAP_PITCH | CAP_BOOT;
/// Queue 0 uses the serialized stock compute scheduler wire profile.
pub const CAP_STOCK: u32 = 64;
pub const CAPS_STOCK: u32 = CAPS | CAP_STOCK;
/// The six additional transforms are admitted only under stock Queue 0.
pub const CAP_AXES: u32 = 128;
pub const CAPS_AXES: u32 = CAPS_STOCK | CAP_AXES;
pub const CTRL_OFFSET: u32 = 0x3000;
pub const BIND_OFFSET: u32 = 0x3100;
pub const REQUEST_OFFSET: u32 = 0x3140;
pub const BOOT_OFFSET: u32 = 0x3200;
pub const BOOT_WORDS: usize = 72;
pub const PACKET_OFFSET: u32 = 0x3800;
pub const ARC_BASE: u32 = 43;
pub const RANKS: u32 = 2;
pub const MODE_QUEUE: u32 = 0;
pub const MODE_DIRECT: u32 = 1;
pub const CW90: u32 = 1;
pub const CCW90: u32 = 2;
pub const TRANSPOSE: u32 = 3;
pub const TRANSVERSE: u32 = 4;
pub const IDENTITY: u32 = 5;
pub const MIRROR_X: u32 = 6;
pub const MIRROR_Y: u32 = 7;
pub const HALF: u32 = 8;
pub const STATE_BOOT: u32 = 1;
pub const STATE_READY: u32 = 2;
pub const STATE_FAULT: u32 = 3;
pub const STATE_BOUND: u32 = 4;
pub const STATE_RUNNING: u32 = 5;
pub const FAULT_ARC: u32 = 1;
pub const FAULT_BOOT: u32 = 2;
pub const FAULT_CONFIG: u32 = 3;
pub const FAULT_BIND: u32 = 4;
pub const FAULT_WINDOW: u32 = 5;
pub const FAULT_SEQ: u32 = 6;
pub const FAULT_REQUEST: u32 = 7;
pub const FAULT_QUEUE: u32 = 8;
pub const FAULT_RECIPE: u32 = 9;
pub const FAULT_LIST: u32 = 10;
pub const FAULT_PROGRAM: u32 = 11;
pub const FAULT_BARRIER: u32 = 12;
pub const FAULT_CHANGED: u32 = 13;
pub const FAULT_COUNTER: u32 = 14;
pub const FAULT_CQ: u32 = 15;
pub const FAULT_TIMEOUT: u32 = 16;
pub const FAULT_TRAP: u32 = 255;
pub const ALIGNMENT: u32 = 128;
pub const GUARD: u32 = 128;
pub const MAX_WIDTH: u32 = 256;
pub const MAX_HEIGHT: u32 = 120;
pub const MAX_STRIDE: u32 = 0x007f_ff80;
pub const BLOCK: u32 = 8;
pub const MAX_JOBS: u32 = 32_767;
pub const TABLE_BYTES: u32 = 2048;
pub const PROGRAM_SLOT: u32 = 512;
pub const PROGRAM_BYTES: u32 = 464;
pub const CTX_IN_TABLE: u32 = 1024;
pub const ECB_IN_TABLE: u32 = 1280;
pub const PACKET_BYTES: u32 = 488;

/// Only `seq` is host-written. Publish it after all request writes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ctrl {
    pub magic: u32,
    pub abi: u32,
    pub caps: u32,
    pub state: u32,
    pub fault: u32,
    pub arc: u32,
    pub rank: u32,
    pub heartbeat: u32,
    pub seq: u32,
    pub ack: u32,
    pub mode: u32,
    pub issued: u32,
    pub completed: u32,
    pub sob: u32,
    pub raw: u32,
    pub last_cg: u32,
    pub ecr: u32,
    pub eret: u32,
    pub efa: u32,
    pub erstatus: u32,
    pub active: u32,
    pub packet_bytes: u32,
    pub queue_words: u32,
    pub header: u32,
    pub polls: u32,
    pub reserved: [u32; 7],
}

impl Ctrl {
    /// Decode independent volatile word reads. Bracket a terminal read with
    /// stable state/sequence reads and independently confirm the raw SOB.
    pub fn from_words(w: [u32; 32]) -> Self {
        Self {
            magic: w[0],
            abi: w[1],
            caps: w[2],
            state: w[3],
            fault: w[4],
            arc: w[5],
            rank: w[6],
            heartbeat: w[7],
            seq: w[8],
            ack: w[9],
            mode: w[10],
            issued: w[11],
            completed: w[12],
            sob: w[13],
            raw: w[14],
            last_cg: w[15],
            ecr: w[16],
            eret: w[17],
            efa: w[18],
            erstatus: w[19],
            active: w[20],
            packet_bytes: w[21],
            queue_words: w[22],
            header: w[23],
            polls: w[24],
            reserved: [w[25], w[26], w[27], w[28], w[29], w[30], w[31]],
        }
    }
}

/// Read-only DCCM snapshot. Once the control magic appears, first check
/// its state, role and caps before trusting any part of this record.
#[repr(C)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootRecord {
    pub magic: u32,
    pub abi: u32,
    pub rank: u32,
    pub aux: [u32; 6],
    pub config: [u32; 63],
}

impl BootRecord {
    #[must_use]
    pub fn from_words(w: [u32; BOOT_WORDS]) -> Self {
        Self {
            magic: w[0],
            abi: w[1],
            rank: w[2],
            aux: core::array::from_fn(|i| w[i + 3]),
            config: core::array::from_fn(|i| w[i + 9]),
        }
    }
}

/// Write once before seq 1. Rank i owns [pool + i * lane_bytes, pool +
/// (i + 1) * lane_bytes). SOB and CG numbers are global (8192 per SM).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Binding {
    pub magic: u32,
    pub abi: u32,
    pub mode: u32,
    pub rank: u32,
    pub pool_lo: u32,
    pub pool_hi: u32,
    pub lane_bytes: u32,
    pub sob_base: u32,
    pub table_lo: u32,
    pub table_hi: u32,
    pub cg_base: u32,
    pub cg_count: u32,
    pub poll_budget: u32,
    pub reserved: [u32; 3],
}

impl Binding {
    #[must_use]
    pub const fn words(self) -> [u32; 16] {
        [
            self.magic,
            self.abi,
            self.mode,
            self.rank,
            self.pool_lo,
            self.pool_hi,
            self.lane_bytes,
            self.sob_base,
            self.table_lo,
            self.table_hi,
            self.cg_base,
            self.cg_count,
            self.poll_budget,
            self.reserved[0],
            self.reserved[1],
            self.reserved[2],
        ]
    }

    #[must_use]
    pub const fn pool(self) -> u64 {
        (self.pool_hi as u64) << 32 | self.pool_lo as u64
    }

    #[must_use]
    pub const fn table(self) -> u64 {
        (self.table_hi as u64) << 32 | self.table_lo as u64
    }

    /// Check numeric limits for the default SCAL configuration. Ownership,
    /// live AUX mappings, both grants and actual allocation sizes must also
    /// be verified by the process that holds the device.
    #[must_use]
    pub fn valid(&self, rank: u32) -> bool {
        const SM2: u32 = 2 * 8192;
        const SM3: u32 = 3 * 8192;
        if rank >= RANKS
            || self.rank != rank
            || self.magic != MAGIC
            || self.abi != ABI
            || self.reserved != [0; 3]
            || self.poll_budget == 0
            || self.pool_hi >> 8 != 0x0010_0160
            || !(self.pool_lo | self.lane_bytes).is_multiple_of(ALIGNMENT)
            || self.lane_bytes < 2 * (2 * GUARD + ALIGNMENT)
            || self.lane_bytes > 0x7fff_ffff
            || u64::from(self.pool_lo) + 2 * u64::from(self.lane_bytes) > 1 << 32
            || !(SM2 + 334..=SM3 - RANKS).contains(&self.sob_base)
        {
            return false;
        }
        match self.mode {
            MODE_DIRECT => self.table() == 0 && self.cg_base == 0 && self.cg_count == 0,
            MODE_QUEUE => {
                let end = self.pool() + 2 * u64::from(self.lane_bytes);
                self.table_hi >> 8 == 0x0010_0160
                    && self.table_lo.is_multiple_of(256)
                    && (0x5000_0000..=0x6000_0000 - TABLE_BYTES).contains(&self.table_lo)
                    && (self.table() >= end || self.table() + u64::from(TABLE_BYTES) <= self.pool())
                    && self.cg_base >= SM3 + 1024
                    && self.cg_count == 128
                    && self.cg_base.is_multiple_of(self.cg_count)
                    && u64::from(self.cg_base) + u64::from(self.cg_count) <= u64::from(SM3 + 1408)
            }
            _ => false,
        }
    }
}

/// Unsigned 8-bit input. Offsets are relative to this rank's lane.
/// Each byte stride equals its row length or a larger multiple of 128.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Request {
    pub seq: u32,
    pub rank: u32,
    pub turn: u32,
    pub width: u32,
    pub height: u32,
    pub src: u32,
    pub dst: u32,
    pub src_stride: u32,
    pub dst_stride: u32,
    pub reserved: [u32; 6],
    pub end_seq: u32,
}

impl Request {
    #[must_use]
    pub const fn words(self) -> [u32; 16] {
        [
            self.seq,
            self.rank,
            self.turn,
            self.width,
            self.height,
            self.src,
            self.dst,
            self.src_stride,
            self.dst_stride,
            self.reserved[0],
            self.reserved[1],
            self.reserved[2],
            self.reserved[3],
            self.reserved[4],
            self.reserved[5],
            self.end_seq,
        ]
    }

    /// Check both disjoint guarded spans, including the extra IRT input row.
    #[must_use]
    pub fn valid(&self, binding: &Binding, seq: u32) -> bool {
        self.validate(binding, seq, false)
    }

    /// Validate against a worker with verified `CAPS_AXES`. The older
    /// `valid` path continues to reject all additional turn codes.
    #[must_use]
    pub fn valid_axes(&self, binding: &Binding, seq: u32) -> bool {
        self.validate(binding, seq, true)
    }

    fn validate(&self, binding: &Binding, seq: u32, axes: bool) -> bool {
        let (cols, rows) = match self.turn {
            CW90 | CCW90 => (self.height, self.width),
            TRANSPOSE | TRANSVERSE if axes && binding.mode == MODE_QUEUE => {
                (self.height, self.width)
            }
            IDENTITY | MIRROR_X | MIRROR_Y | HALF if axes && binding.mode == MODE_QUEUE => {
                (self.width, self.height)
            }
            _ => return false,
        };
        let pitch = |bytes: u32, row: u32| {
            bytes == row || (row < bytes && bytes <= MAX_STRIDE && bytes.is_multiple_of(ALIGNMENT))
        };
        if !binding.valid(self.rank)
            || !(2..=MAX_JOBS + 1).contains(&seq)
            || self.seq != seq
            || self.end_seq != seq
            || self.reserved != [0; 6]
            || !(BLOCK..=MAX_WIDTH).contains(&self.width)
            || !(BLOCK..=MAX_HEIGHT).contains(&self.height)
            || !(self.width | self.height).is_multiple_of(BLOCK)
            || !pitch(self.src_stride, self.width)
            || !pitch(self.dst_stride, cols)
            || !(self.src | self.dst).is_multiple_of(ALIGNMENT)
            || self.src < GUARD
            || self.dst < GUARD
        {
            return false;
        }
        // Reserve one additional row below the base for vertically
        // reversed input. The pitch check above limits this addition.
        let prefix = if matches!(self.turn, MIRROR_Y | HALF) {
            self.src_stride + GUARD
        } else {
            GUARD
        };
        if self.src < prefix {
            return false;
        }
        let src_end = u64::from(self.src)
            + u64::from(self.src_stride) * u64::from(self.height)
            + u64::from(self.width + GUARD);
        let dst_end = u64::from(self.dst)
            + u64::from(self.dst_stride) * u64::from(rows - 1)
            + u64::from(cols + GUARD);
        src_end.max(dst_end) <= u64::from(binding.lane_bytes)
            && (src_end <= u64::from(self.dst - GUARD) || dst_end <= u64::from(self.src - prefix))
    }
}

const _: () = {
    assert!(size_of::<Ctrl>() == 128);
    assert!(size_of::<Binding>() == 64);
    assert!(size_of::<Request>() == 64);
    assert!(size_of::<BootRecord>() == BOOT_WORDS * 4);
};

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::offset_of;

    #[test]
    fn all_rot_wire_offsets_are_contiguous_and_match_the_trap() {
        macro_rules! offsets {
            ($t:ty, $($name:ident),+) => {
                for (i, offset) in [$(offset_of!($t, $name)),+].into_iter().enumerate() {
                    assert_eq!(offset, 4 * i);
                }
            };
        }
        offsets!(
            Ctrl,
            magic,
            abi,
            caps,
            state,
            fault,
            arc,
            rank,
            heartbeat,
            seq,
            ack,
            mode,
            issued,
            completed,
            sob,
            raw,
            last_cg,
            ecr,
            eret,
            efa,
            erstatus,
            active,
            packet_bytes,
            queue_words,
            header,
            polls,
            reserved
        );
        offsets!(
            Binding,
            magic,
            abi,
            mode,
            rank,
            pool_lo,
            pool_hi,
            lane_bytes,
            sob_base,
            table_lo,
            table_hi,
            cg_base,
            cg_count,
            poll_budget,
            reserved
        );
        offsets!(
            Request, seq, rank, turn, width, height, src, dst, src_stride, dst_stride, reserved
        );
        assert_eq!(offset_of!(Request, end_seq), 60);
        offsets!(BootRecord, magic, abi, rank, aux);
        assert_eq!(offset_of!(BootRecord, config), 36);
        let boot = BootRecord::from_words(core::array::from_fn(|i| i as u32));
        assert_eq!(boot.aux, [3, 4, 5, 6, 7, 8]);
        assert_eq!(boot.config, core::array::from_fn(|i| i as u32 + 9));
        let c = Ctrl::from_words(core::array::from_fn(|i| i as u32));
        assert_eq!([c.ecr, c.eret, c.efa, c.erstatus], [16, 17, 18, 19]);
        assert_eq!(c.reserved, [25, 26, 27, 28, 29, 30, 31]);
    }
}
