// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in GPQ1 binding and stock scheduler Q0 packet preflight. The wire
//! is specific to the pinned 1.24.2 compute scheduler (upstream PDMA_CAPTURE.md).
use super::*;

pub const CAP_STOCK_Q0: u32 = 512;
pub const STOCK_LEASE_MAGIC: u32 = 0x3151_5047;
pub const STOCK_HEADER_WORDS: u32 = 3;

impl Role {
    /// This profile replaces the experimental multi-queue grammar. The
    /// mode-1 capabilities use the same descriptor wire as the older image.
    pub const fn stock_caps(self) -> u32 {
        (self.caps() & !CAP_QUEUE_BATCH) | CAP_STOCK_Q0
    }
}

/// Exactly three little-endian words precede the 20-byte transfer records.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct StockHeader {
    pub flags: u32,
    pub pay_data: u32,
    pub pay_addr: u32,
}

impl StockHeader {
    /// Normalize the internal wire for the common structural checks. W0
    /// here is synthesized for validation only. Never submit it to Q0.
    pub(super) fn normalized(self, role: Role) -> Result<QueueBatchHdr, ValidationError> {
        let op = self.flags & 15;
        if matches!(op, CMD_BATCH_WITH_FRAG_CAST | CMD_BATCH_NO_FRAG_CAST)
            || self.flags & 0x1fc0_0000 != 0
        {
            return Err(ValidationError::UnsupportedReduction);
        }
        if op != CMD_BATCH_WITH_FRAG {
            return Err(ValidationError::BadOpcode(op));
        }
        let (group, dir) = match role {
            Role::Rx => (GROUP_RX, DIR_DEV2HOST),
            Role::Tx => (GROUP_TX_DATA, DIR_HOST2DEV),
        };
        if self.flags >> 4 & 3 != dir {
            return Err(ValidationError::BadDirection);
        }
        let count = self.flags >> 18 & 7;
        if !(1..=MAX_BATCH_COUNT as u32).contains(&count)
            || self.flags != (count << 18) | (1 << 17) | (dir << 4)
        {
            return Err(ValidationError::BadQueuePkt);
        }
        if self.pay_data != SOB_ADD_FLAG | 1 || !sm_sob_lbw_valid(self.pay_addr) {
            return Err(ValidationError::BadAddr);
        }
        Ok(QueueBatchHdr {
            word0: group << 5,
            word1: self.flags,
            pay_data: self.pay_data,
            pay_addr: self.pay_addr,
        })
    }
}

/// Complete lease at LEASE_OFFSET, selected by CAP_STOCK_Q0. Each grant is
/// single-generation. Keep it immutable until all producer and DMA work is
/// drained and the no-access generation has been acknowledged.
#[derive(Clone, Copy, Default, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct StockLease {
    pub magic: u32,
    pub seq: u32,
    pub role: u32,
    pub queue_mask: u32,
    pub hbm: PdmaWindow,
    pub sram: PdmaWindow,
    pub host: PdmaWindow,
    /// Absolute rotating CG short SOB IDs. Never poll these as receipts.
    pub sob_first: u32,
    pub sob_count: u32,
    /// A separate, unmonitored private receipt range, one per physical queue.
    pub receipt_first: u32,
    pub watchdog_mask: u32,
    pub first_slot: u32,
    /// Expected starting raw receipt count, without a wrap.
    pub initial: u32,
    pub commands: u32,
    pub reserved: [u32; 9],
}

/// A command needs both its private WRCOMP and the exact scheduler target.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StockCompletion {
    pub cg_sob: u32,
    pub receipt_sob: u32,
    pub receipt_value: u32,
}

impl StockLease {
    pub fn validate(&self, role: Role, seq: u32) -> Result<QueueLease, ValidationError> {
        if self.magic != STOCK_LEASE_MAGIC
            || self.queue_mask != 1
            || self.watchdog_mask != 0
            || self.sob_count < 2
            || self.first_slot >= self.sob_count
            || self.commands == 0
            || self.initial >= SOB_VAL_MAX
            || self.commands > SOB_VAL_MAX - self.initial
            || self.reserved != [0; 9]
        {
            return Err(ValidationError::BadCtrl);
        }
        if self.hbm.is_empty() || self.host.is_empty() || !self.sram.is_empty() {
            return Err(ValidationError::BadAddr);
        }
        let common = QueueLease {
            magic: LEASE_MAGIC,
            seq: self.seq,
            role: self.role,
            queue_mask: self.queue_mask,
            hbm: self.hbm,
            sram: self.sram,
            host: self.host,
            sob_first: self.sob_first,
            sob_count: self.sob_count,
            receipt_first: self.receipt_first,
            watchdog_mask: self.watchdog_mask,
            reserved: [0; 12],
        };
        common.validate(role, seq)?;
        Ok(common)
    }

    pub fn words(&self, role: Role, seq: u32) -> Result<[u32; 32], ValidationError> {
        let mut words = self.validate(role, seq)?.words(role, seq)?;
        words[0] = STOCK_LEASE_MAGIC;
        words[20..23].copy_from_slice(&[self.first_slot, self.initial, self.commands]);
        Ok(words)
    }

    /// Use the next sequence only after quiescence. All grant words must
    /// be zero and the ARC must acknowledge revocation before release.
    pub fn revoke(role: Role, seq: u32) -> Result<[u32; 32], ValidationError> {
        if seq == 0 {
            return Err(ValidationError::BadCtrl);
        }
        let mut words = [0; 32];
        words[..3].copy_from_slice(&[STOCK_LEASE_MAGIC, seq, role as u32]);
        Ok(words)
    }

    pub fn completion(
        &self,
        role: Role,
        seq: u32,
        retired: u32,
    ) -> Result<StockCompletion, ValidationError> {
        self.validate(role, seq)?;
        if retired >= self.commands {
            return Err(ValidationError::BadCtrl);
        }
        Ok(StockCompletion {
            cg_sob: self.sob_first + (self.first_slot + retired) % self.sob_count,
            receipt_sob: self.receipt_first,
            receipt_value: self.initial + retired + 1,
        })
    }

    /// Check one whole, resolved Q0 packet against the generation. Only
    /// ordinary nonempty, nonoverlapping host/device transfers are allowed.
    pub fn admit(
        &self,
        role: Role,
        seq: u32,
        retired: u32,
        header: StockHeader,
        transfers: &[QueueTransfer],
    ) -> Result<StockCompletion, ValidationError> {
        let common = self.validate(role, seq)?;
        let mut batch = QueueBatch {
            hdr: header.normalized(role)?,
            transfers: [QueueTransfer::default(); MAX_BATCH_COUNT],
        };
        if batch.batch_count() != transfers.len() {
            return Err(ValidationError::BadQueuePkt);
        }
        batch.transfers[..transfers.len()].copy_from_slice(transfers);
        let (sob, delta) = common.admit(role, seq, 0, &batch)?;
        let target = self.completion(role, seq, retired)?;
        if sob != target.cg_sob || delta != 1 {
            return Err(ValidationError::BadAddr);
        }
        for (i, transfer) in transfers.iter().enumerate() {
            if transfers[..i].iter().any(|prior| {
                spans_overlap(
                    transfer.dst(),
                    transfer.transfer_size,
                    prior.dst(),
                    prior.transfer_size,
                )
            }) {
                return Err(ValidationError::BadAddr);
            }
        }
        Ok(target)
    }
}

const _: () = {
    assert!(size_of::<StockHeader>() == STOCK_HEADER_WORDS as usize * 4);
    assert!(offset_of!(StockHeader, pay_addr) == 8);
    assert!(size_of::<StockLease>() == 128);
    assert!(offset_of!(StockLease, hbm) == 16);
    assert!(offset_of!(StockLease, sram) == 32);
    assert!(offset_of!(StockLease, host) == 48);
    assert!(offset_of!(StockLease, sob_first) == 64);
    assert!(offset_of!(StockLease, receipt_first) == 72);
    assert!(offset_of!(StockLease, first_slot) == 80);
    assert!(offset_of!(StockLease, initial) == 84);
    assert!(offset_of!(StockLease, commands) == 88);
    assert!(offset_of!(StockLease, reserved) == 92);
};
