// SPDX-License-Identifier: Apache-2.0 OR MIT
use super::*;

/// Exclusive per-generation pin and completion policy for PDMA queues.
/// Every supplied window stays pinned until the engine has acknowledged
/// quiescence. No other producer may increment these short SOBs.
#[derive(Clone, Copy, Default, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct QueueLease {
    pub magic: u32,
    pub seq: u32,
    pub role: u32,
    pub queue_mask: u32,
    pub hbm: PdmaWindow,
    pub sram: PdmaWindow,
    pub host: PdmaWindow,
    pub sob_first: u32,
    pub sob_count: u32,
    /// One private SOB per queue to retire batches without a payload.
    pub receipt_first: u32,
    pub watchdog_mask: u32,
    pub reserved: [u32; 12],
}

impl QueueLease {
    pub fn validate(&self, role: Role, seq: u32) -> Result<(), ValidationError> {
        let n = role.max_queues();
        if self.magic != LEASE_MAGIC
            || self.role != role as u32
            || self.seq != seq
            || seq == 0
            || self.queue_mask == 0
            || self.queue_mask >> n != 0
            || self.watchdog_mask >> CG_COUNT != 0
            || self.reserved != [0; 12]
            || self.sob_first >= SOB_MAX
            || self.sob_count == 0
            || self.sob_count > 8192 - (self.sob_first & 8191)
            || self.receipt_first >= SOB_MAX
            || n > 8192 - (self.receipt_first & 8191)
            || self.receipt_first < self.sob_first + self.sob_count
                && self.sob_first < self.receipt_first + n
        {
            return Err(ValidationError::BadCtrl);
        }
        if !self.hbm.valid_optional(WIN_HBM)
            || !self.sram.valid_optional(WIN_SRAM)
            || !self.host.valid_optional(WIN_HOST)
            || self.hbm.is_empty() && self.sram.is_empty()
        {
            return Err(ValidationError::BadAddr);
        }
        Ok(())
    }

    /// Cross-check the command's entire SOB grant against the active SCAL
    /// credit pairs and watchdog table before publishing a queue binding.
    /// Pass the physical queue order from `engine_config_t`.
    pub fn check_reservations(
        &self,
        role: Role,
        seq: u32,
        credits: &[u32],
        watchdogs: &[u32; CG_COUNT as usize],
    ) -> Result<(), ValidationError> {
        self.validate(role, seq)?;
        let n = role.max_queues();
        if credits.len() != n as usize {
            return Err(ValidationError::BadCtrl);
        }
        let leased = |id: u32| {
            id.wrapping_sub(self.sob_first) < self.sob_count
                || id.wrapping_sub(self.receipt_first) < n
        };
        for (q, &id) in credits.iter().enumerate() {
            if id >= SOB_MAX - 1
                || id & 8191 == 8191
                || leased(id)
                || leased(id + 1)
                || credits[..q].iter().any(|&prior| prior.abs_diff(id) < 2)
            {
                return Err(ValidationError::BadAddr);
            }
        }
        for (k, &id) in watchdogs.iter().enumerate() {
            if id != 0 && leased(id) {
                return Err(ValidationError::BadAddr);
            }
            if self.watchdog_mask & (1 << k) != 0
                && (id == 0
                    || id >= SOB_MAX
                    || credits.iter().any(|&base| id.wrapping_sub(base) < 2))
            {
                return Err(ValidationError::BadWatchdog);
            }
        }
        Ok(())
    }

    pub fn words(&self, role: Role, seq: u32) -> Result<[u32; 32], ValidationError> {
        self.validate(role, seq)?;
        let mut w = [0; 32];
        w[..4].copy_from_slice(&[self.magic, seq, self.role, self.queue_mask]);
        w[4..8].copy_from_slice(&self.hbm.words());
        w[8..12].copy_from_slice(&self.sram.words());
        w[12..16].copy_from_slice(&self.host.words());
        w[16..20].copy_from_slice(&[
            self.sob_first,
            self.sob_count,
            self.receipt_first,
            self.watchdog_mask,
        ]);
        Ok(w)
    }

    /// Return the exact (absolute short SOB ID, positive increment).
    /// SCAL's boot-time credit/watchdog assignments are independently
    /// checked on the ARC before consuming the batch.
    pub fn admit(
        &self,
        role: Role,
        seq: u32,
        queue: u32,
        batch: &QueueBatch,
    ) -> Result<(u32, u32), ValidationError> {
        self.validate(role, seq)?;
        batch.validate(role, queue)?;
        if self.queue_mask & (1 << queue) == 0 {
            return Err(ValidationError::BadQueuePkt);
        }
        let h = batch.hdr;
        if h.word0 & (1 << 9) != 0 && self.watchdog_mask & (1 << ((h.word0 >> 11) & 15)) == 0 {
            return Err(ValidationError::BadWatchdog);
        }
        let receipt = if h.word1 & (1 << 17) == 0 {
            (self.receipt_first + queue, 1)
        } else {
            let rel = h.pay_addr - 0xfc10_0000;
            let sob = ((rel >> 21) << 13) | ((rel >> 2) & 8191);
            if !(self.sob_first..self.sob_first + self.sob_count).contains(&sob) {
                return Err(ValidationError::BadAddr);
            }
            (sob, h.pay_data & SOB_VAL_MAX)
        };
        let count = (h.word1 >> 18) & 7;
        for x in &batch.transfers[..count as usize] {
            let bytes = x.transfer_size;
            if bytes == 0 {
                continue;
            } // exactly one checked empty sync
            let contains = |a| {
                self.hbm.contains(a, bytes)
                    || self.sram.contains(a, bytes)
                    || self.host.contains(a, bytes)
            };
            if !contains(x.dst()) || h.word1 & (1 << 21) == 0 && !contains(x.src()) {
                return Err(ValidationError::BadAddr);
            }
        }
        Ok(receipt)
    }
}

#[test]
fn reservations_cover_receipts_and_unused_sobs() {
    let lease = QueueLease {
        magic: LEASE_MAGIC,
        seq: 1,
        role: Role::Tx as u32,
        hbm: PdmaWindow {
            base: HBM_USER_BASE,
            bytes: 4096,
            alignment: 128,
        },
        queue_mask: 1,
        sob_first: 16,
        sob_count: 256,
        receipt_first: 512,
        watchdog_mask: 4,
        ..QueueLease::default()
    };
    let mut wd = [0; CG_COUNT as usize];
    wd[2] = 1001;
    let check = |base, table: &[u32; CG_COUNT as usize]| {
        lease.check_reservations(Role::Tx, 1, &[base, 900, 902], table)
    };
    assert!(check(14, &wd).is_ok());
    for id in [15, 16, 271, 511, 514, 899, 903, 8191] {
        assert_eq!(check(id, &wd), Err(ValidationError::BadAddr));
    }
    wd[15] = 514;
    assert_eq!(check(8, &wd), Err(ValidationError::BadAddr));
    wd[15] = 0;
    for id in [0, 8, 903, SOB_MAX] {
        wd[2] = id;
        assert_eq!(check(8, &wd), Err(ValidationError::BadWatchdog));
    }
}

const _: () = {
    use core::mem::{offset_of, size_of};
    assert!(size_of::<QueueLease>() == 128);
    assert!(offset_of!(QueueLease, hbm) == 16);
    assert!(offset_of!(QueueLease, sram) == 32);
    assert!(offset_of!(QueueLease, host) == 48);
    assert!(offset_of!(QueueLease, sob_first) == 64);
    assert!(offset_of!(QueueLease, reserved) == 80);
};
