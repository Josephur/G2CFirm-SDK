// SPDX-License-Identifier: MIT OR Apache-2.0
//! G2CF engine DMA control ABI shared with `g2cf-arc-edma/edma_abi.h`.
//! V2 accepts caller-owned windows and completion objects. In V1 the
//! host reserves the full HBM pool, both SRAM slots and one short SM2
//! SOB per active rank. Ranks are dense compute-cluster indices. Physical
//! ARC numbers need not be consecutive within the active cluster.

mod ring;
use crate::ProtoError;
use crate::mem_map::{SRAM_BASE_ADDR, SRAM_SIZE};
use crate::mme_indirect::is_valid_user_hbm_va;
use core::mem::{offset_of, size_of};
pub use ring::*;

pub const CTRL_OFFSET: u32 = 0x3000;
pub const MAGIC: u32 = 0x3144_3247;
pub const ABI: u32 = 1;
pub const CAPS: u32 = 3;
pub const LOOP_CAPS: u32 = 15;
pub const STREAM_CAPS: u32 = 31;
pub const STATE_BOOT: u32 = 1;
pub const STATE_READY: u32 = 2;
pub const STATE_FAULT: u32 = 3;
// gaudi2_arc_common_packets.h distinguishes eight physical eDMA ARCs
// (33..=40) from GAUDI2_MAX_EDMA_COUNT in the compute group.
pub const ARC_FIRST: u32 = 33;
pub const MAX_RANKS: u32 = 8;
pub const COMPUTE_RANKS: u32 = 5;
pub const H2S: u32 = 0;
pub const S2H: u32 = 1;
pub const ALIGNMENT: u32 = 128;
pub const CHUNK: u32 = 1 << 20;
pub const SLOT_BYTES: u32 = MAX_RANKS * CHUNK;
pub const OUTPUT_OFF: u32 = 2 * SLOT_BYTES;
pub const POOL_BYTES: u32 = 2 * OUTPUT_OFF;
pub const SOB_FIRST: u32 = 512;
/// Short SOB increment by one, per Gaudi 2 sob_objs_regs.h.
pub const SOB_ADD: u32 = crate::network::sm2::SOB_ADD_ONE;
pub const MAX_SEQ: u32 = 4096;

/// Little-endian DCCM control words. Publish direction and pool before seq.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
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
    pub direction: u32,
    pub pool_lo: u32,
    pub pool_hi: u32,
    pub pool_bytes: u32,
    pub issued: u32,
    pub completed: u32,
    pub ecr: u32,
    pub eret: u32,
    pub efa: u32,
    pub erstatus: u32,
    pub rank_count: u32,
    pub last_sob: u32,
    pub last_bytes: u32,
    pub last_slot: u32,
    pub reserved: [u32; 8],
}

const _: () = {
    assert!(size_of::<Ctrl>() == 128);
    assert!(CTRL_OFFSET + size_of::<Ctrl>() as u32 <= crate::arc_engine::ENGINE_ARC_DCCM_SIZE);
    assert!(POOL_BYTES == 32 << 20);
    assert!((2 * SLOT_BYTES) as u64 <= SRAM_SIZE);
    assert!(SOB_FIRST + MAX_RANKS <= 8192);
    assert!(MAX_SEQ <= 0x7fff);
};

// Use the same word indices for compile-time offsets and header parity.
macro_rules! control_layout {
    ($($name:ident = $index:literal),+ $(,)?) => {
        const _: () = {
            $(assert!(offset_of!(Ctrl, $name) == 4 * $index);)+
        };
    };
}
control_layout!(
    magic = 0,
    abi = 1,
    caps = 2,
    state = 3,
    fault = 4,
    arc = 5,
    rank = 6,
    heartbeat = 7,
    seq = 8,
    ack = 9,
    direction = 10,
    pool_lo = 11,
    pool_hi = 12,
    pool_bytes = 13,
    issued = 14,
    completed = 15,
    ecr = 16,
    eret = 17,
    efa = 18,
    erstatus = 19,
    rank_count = 20,
    last_sob = 21,
    last_bytes = 22,
    last_slot = 23,
    reserved = 24,
);

/// One rank's transfer. Addresses are full device VAs. The SOB is the
/// absolute index within SM2 and receives one increment per transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    pub src: u64,
    pub dst: u64,
    pub slot: u32,
    pub direction: u32,
    pub sob: u32,
    pub bytes: u32,
}

impl Plan {
    /// Resolve a one-based sequence into H2S 0, H2S 1, S2H 0, S2H 1.
    /// The 32 MiB HBM pool must be aligned to a 128-byte cache line.
    /// The caller must check rank membership and backing allocation
    /// ownership, then wait for each transfer before reusing its slot.
    // All rank slices fit both slots and the disjoint HBM halves.
    pub fn new(base: u64, rank: u32, seq: u32) -> Result<Self, ProtoError> {
        if !base.is_multiple_of(u64::from(ALIGNMENT)) {
            return Err(ProtoError::InvalidAlignment);
        }
        if rank >= MAX_RANKS
            || !(1..=MAX_SEQ).contains(&seq)
            || !is_valid_user_hbm_va(base)
            || !base
                .checked_add(u64::from(POOL_BYTES - 1))
                .is_some_and(is_valid_user_hbm_va)
        {
            return Err(ProtoError::OutOfRange);
        }
        let phase = (seq - 1) & 3;
        let slot = phase & 1;
        let direction = phase >> 1;
        let offset = u64::from(slot * SLOT_BYTES + rank * CHUNK);
        let sram = SRAM_BASE_ADDR + offset;
        let (src, dst) = if direction == H2S {
            (base + offset, sram)
        } else {
            (sram, base + u64::from(OUTPUT_OFF) + offset)
        };
        Ok(Self {
            src,
            dst,
            slot,
            direction,
            sob: SOB_FIRST + rank,
            bytes: CHUNK,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x1001_6000_8000_0000;

    #[test]
    fn every_sequence_uses_ordered_disjoint_rank_slices_and_one_sob_per_rank() {
        assert_eq!((COMPUTE_RANKS, MAX_RANKS, MAX_SEQ), (5, 8, 4096));
        assert_eq!(SOB_ADD, 0x8000_0001);
        for seq in 1..=4096 {
            let (direction, slot) = match seq % 4 {
                1 => (H2S, 0),
                2 => (H2S, 1),
                3 => (S2H, 0),
                _ => (S2H, 1),
            };
            let mut sram = 0x1000_ffff_fd00_0000 + (u64::from(slot) << 23);
            let mut hbm = BASE + (u64::from(slot) << 23) + (u64::from(direction) << 24);
            for rank in 0..8 {
                let plan = Plan::new(BASE, rank, seq).unwrap();
                assert_eq!((plan.direction, plan.slot), (direction, slot));
                assert_eq!((plan.sob, plan.bytes), (512 + rank, 1 << 20));
                if direction == H2S {
                    assert_eq!((plan.src, plan.dst), (hbm, sram));
                } else {
                    assert_eq!((plan.src, plan.dst), (sram, hbm));
                }
                hbm += u64::from(plan.bytes);
                sram += u64::from(plan.bytes);
            }
            assert!(hbm <= BASE + (32 << 20));
            assert!(sram <= SRAM_BASE_ADDR + (16 << 20));
        }
    }

    #[test]
    fn final_rank_fits_at_the_hbm_limit_and_carries_the_high_word() {
        let end = 0x1001_6100_0000_0000;
        let last_base = end - (32 << 20);
        let last = Plan::new(last_base, 7, MAX_SEQ).unwrap();
        assert_eq!(last.src, SRAM_BASE_ADDR + (15 << 20));
        assert_eq!(last.dst + u64::from(last.bytes), end);
        assert_eq!(last.sob, 519);
        assert_eq!(
            Plan::new(0x1001_6000_fff0_0000, 1, 1).unwrap().src,
            0x1001_6001_0000_0000
        );
        assert_eq!(
            Plan::new(0x1001_6000_ff00_0000, 0, 3).unwrap().dst,
            0x1001_6001_0000_0000
        );
        assert_eq!(
            Plan::new(last_base + 128, 0, 1),
            Err(ProtoError::OutOfRange)
        );
    }

    #[test]
    fn invalid_pool_rank_or_sequence_cannot_wrap_into_another_transfer() {
        for base in [0, SRAM_BASE_ADDR, 0x1001_5fff_ffff_ff80, u64::MAX - 127] {
            assert_eq!(Plan::new(base, 0, 1), Err(ProtoError::OutOfRange));
        }
        for offset in [1, 4, 64, 127] {
            assert_eq!(
                Plan::new(BASE + offset, 0, 1),
                Err(ProtoError::InvalidAlignment)
            );
        }
        assert!(Plan::new(BASE + 128, 0, 1).is_ok());
        for rank in [8, 33, u32::MAX] {
            assert_eq!(Plan::new(BASE, rank, 1), Err(ProtoError::OutOfRange));
        }
        for seq in [0, 4097, u32::MAX] {
            assert_eq!(Plan::new(BASE, 0, seq), Err(ProtoError::OutOfRange));
        }
    }
}
