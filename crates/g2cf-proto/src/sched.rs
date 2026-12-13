// SPDX-License-Identifier: MIT OR Apache-2.0
//! Private ARCFARM_0 loop ABI. A dedicated compute1 CCB holds one
//! 256-byte command and a disjoint 64-entry host token ring. A DCCM
//! sequence publishes the command only after the previous ACK.

use crate::ProtoError;
use core::mem::{offset_of, size_of};

pub const MAGIC: u32 = 0x3153_3247;
pub const ABI: u32 = 1;
/// Bounded branch, HBM stop polling and four-byte ring writes.
pub const CAPS: u32 = 7;
pub const MIXED_CAPS: u32 = 31;
pub const CTRL_OFFSET: u32 = 0x3000;
pub const OPCODE: u32 = 0x3150_4f4c;
pub const RING_OFFSET: u32 = 0x1000;
pub const SLOTS: u32 = 64;
pub const LIMIT: u32 = 1;
pub const STOP: u32 = 2;
pub const EOS: u32 = 3;
pub const CCB_BYTES: u32 = 65536;
pub const COMMAND_WORDS: usize = 64;

#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct Ctrl {
    pub magic: u32,
    pub abi: u32,
    pub caps: u32,
    pub state: u32,
    pub fault: u32,
    pub arc: u32,
    pub clock_build: u32,
    pub heartbeat: u32,
    pub seq: u32,
    pub ack: u32,
    pub flag_page: u32,
    pub host_base: u32,
    pub size: u32,
    pub reserved: u32,
    pub count: u32,
    pub reason: u32,
    pub ecr: u32,
    pub eret: u32,
    pub efa: u32,
    pub erstatus: u32,
    pub last_token: u32,
    pub flag: u32,
    pub polls: u32,
    pub gaps: u32,
    pub gap_min: u32,
    pub gap_max: u32,
    pub gap_sum: u32,
    pub span: u32,
    pub now: u32,
    pub bound_base: u32,
    pub bound_size: u32,
    pub config_bytes: u32,
}

const _: () = {
    assert!(size_of::<Ctrl>() == 128);
    assert!(offset_of!(Ctrl, seq) == 32);
    assert!(offset_of!(Ctrl, ecr) == 64);
    assert!(offset_of!(Ctrl, config_bytes) == 124);
    assert!(4 * COMMAND_WORDS == crate::arc_engine::SCHED_ARC_CCB_STREAM_BUFF_SIZE);
    assert!(RING_OFFSET + SLOTS * 4 <= CCB_BYTES);
};

/// The SCAL owner must separately verify the two live allocations.
/// Tier B gaudi2_arc_common_packets.h regions 9 (PCIe) and 5 (HBM1).
// TODO(rusty-bends-overhaul): Reject aliases, partial pages and ring wrap outside the CCB.
pub const fn valid_buffers(host: u32, size: u32, flag: u32) -> bool {
    host & 0xf000_ffff == 0x9000_0000 && size == CCB_BYTES && flag & 0xf000_0fff == 0x5000_0000
}

#[derive(Clone, Copy, Debug)]
pub struct Command {
    pub limit: u32,
    pub head: u32,
    pub seed: u32,
    pub delta: u32,
    pub eos: u32,
    /// Zero disables the device producer's stop request.
    pub stop_after: u32,
    pub initial_stop: bool,
}

impl Command {
    /// Encode one ARC command as little-endian words for the SCAL owner.
    // TODO(rusty-bends-overhaul): A generation can traverse the ring at most once.
    pub fn encode(self, seq: u32) -> Result<[u32; COMMAND_WORDS], ProtoError> {
        if seq == 0
            || !(1..=SLOTS).contains(&self.limit)
            || self.head >= SLOTS
            || self.stop_after > self.limit
            || self.delta == 0
        {
            return Err(ProtoError::OutOfRange);
        }
        let mut buf = [0; COMMAND_WORDS];
        buf[..9].copy_from_slice(&[
            OPCODE,
            seq,
            self.limit,
            self.head,
            self.seed,
            self.delta,
            self.eos,
            self.stop_after,
            self.initial_stop.into(),
        ]);
        buf[COMMAND_WORDS - 1] = seq;
        Ok(buf)
    }

    /// Independent closed-form host oracle for the recurrent test body.
    /// The HBM flag takes precedence over EOS and the iteration bound.
    pub fn expected(self, ring: &mut [u32; SLOTS as usize]) -> Result<(u32, u32, u32), ProtoError> {
        self.encode(1)?;
        if self.initial_stop {
            return Ok((0, STOP, self.seed));
        }
        for i in 1..=self.limit {
            let token = self.seed.wrapping_add(i.wrapping_mul(self.delta));
            ring[((self.head + i - 1) % SLOTS) as usize] = token;
            let reason = if self.stop_after == i {
                STOP
            } else if self.eos == token {
                EOS
            } else if self.limit == i {
                LIMIT
            } else {
                continue;
            };
            return Ok((i, reason, token));
        }
        Err(ProtoError::OutOfRange)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const C: Command = Command {
        limit: 32,
        head: 60,
        seed: u32::MAX - 1,
        delta: 1,
        eos: 42,
        stop_after: 16,
        initial_stop: false,
    };
    #[test]
    fn rejects_invalid_command_and_mapping() {
        assert!(C.encode(0).is_err());
        for cmd in [
            Command { limit: 0, ..C },
            Command { limit: 65, ..C },
            Command { head: 64, ..C },
            Command { delta: 0, ..C },
            Command {
                stop_after: 33,
                ..C
            },
        ] {
            assert!(cmd.encode(1).is_err());
        }
        assert!(valid_buffers(0x9fff0000, CCB_BYTES, 0x5ffff000));
        for (base, bytes, flag) in [
            (0x90000080, CCB_BYTES, 0x50000000),
            (0x90000000, CCB_BYTES, 0x50000004),
            (0x90000000, CCB_BYTES, 0x40000000),
            (0x80000000, CCB_BYTES, 0x50000000),
            (0x90000000, 4096, 0x50000000),
        ] {
            assert!(!valid_buffers(base, bytes, flag));
        }
    }
    #[test]
    fn branch_precedence_and_token_wrap() {
        let mut ring = [99; 64];
        assert_eq!(C.expected(&mut ring), Ok((16, STOP, 14)));
        assert_eq!(ring[60..], [u32::MAX, 0, 1, 2]);
        assert_eq!(ring[11], 14);
        assert_eq!(ring[12..60], [99; 48]);
        for (cmd, expected) in [
            (
                Command {
                    initial_stop: true,
                    ..C
                },
                (0, STOP, C.seed),
            ),
            (Command { eos: 0, ..C }, (2, EOS, 0)),
            (Command { eos: 14, ..C }, (16, STOP, 14)),
            (Command { stop_after: 0, ..C }, (32, LIMIT, 30)),
        ] {
            assert_eq!(cmd.expected(&mut ring), Ok(expected));
        }
    }
    #[test]
    fn wire_constants_and_generation() {
        let buf = C.encode(5).unwrap();
        assert_eq!(buf[..9], [OPCODE, 5, 32, 60, u32::MAX - 1, 1, 42, 16, 0]);
        assert!(buf[9..63].iter().all(|&v| v == 0));
        assert_eq!(buf[63], 5);
    }
}
