// SPDX-License-Identifier: MIT OR Apache-2.0
//! GPQ2 RX only. One compute queue, two ordered producers and two distinct
//! private WRCOMP counters. See upstream PDMA_CAPTURE.md for the measured wire.
use super::*;

pub const CAP_DEVICE_Q0: u32 = 1024;
pub const DEVICE_LEASE_MAGIC: u32 = 0x3251_5047;
pub const DEVICE_RX_CAPS: u32 = (RX_CAPS & !CAP_QUEUE_BATCH) | CAP_DEVICE_Q0;

impl Ctrl {
    /// The GPQ2 worker cannot take a GPQ1 or experimental lease.
    pub const fn is_ready_for_device(self) -> bool {
        self.is_ready_with_caps(Role::Rx, DEVICE_RX_CAPS)
    }
}

/// Alternative RX-only lease at LEASE_OFFSET. The D2H range and the device
/// range must be disjoint. D2H uses receipt_first, copy and uniform fill
/// share receipt_first + 1. Each route has its own budget and CG cursor.
#[derive(Clone, Copy, Default, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct DeviceLease {
    pub magic: u32,
    pub seq: u32,
    pub role: u32,
    pub queue_mask: u32,
    pub hbm: PdmaWindow,
    pub sram: PdmaWindow,
    pub host: PdmaWindow,
    pub sob_first: u32,
    pub sob_count: u32,
    pub receipt_first: u32,
    pub watchdog_mask: u32,
    pub first_slot: u32,
    pub initial: u32,
    pub commands: u32,
    pub device_first: u32,
    pub device_count: u32,
    pub device_slot: u32,
    pub device_initial: u32,
    pub device_commands: u32,
    pub reserved: [u32; 4],
}

impl DeviceLease {
    /// A host-side view of just the D2H grant. Do not publish this projection.
    pub fn download(&self) -> StockLease {
        StockLease {
            magic: STOCK_LEASE_MAGIC,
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
            first_slot: self.first_slot,
            initial: self.initial,
            commands: self.commands,
            reserved: [0; 9],
        }
    }

    fn local(&self) -> StockLease {
        // Both validators must reserve both receipts. Only the actual
        // completion target uses the second receipt, after this check.
        StockLease {
            sob_first: self.device_first,
            sob_count: self.device_count,
            first_slot: self.device_slot,
            initial: self.device_initial,
            commands: self.device_commands,
            ..self.download()
        }
    }

    pub fn validate(&self, seq: u32) -> Result<[QueueLease; 2], ValidationError> {
        if self.magic != DEVICE_LEASE_MAGIC || self.reserved != [0; 4] {
            return Err(ValidationError::BadCtrl);
        }
        if self.hbm.alignment < 128 {
            return Err(ValidationError::BadAddr);
        }
        let a = self.download().validate(Role::Rx, seq)?;
        let b = self.local().validate(Role::Rx, seq)?;
        if a.sob_first < b.sob_first + b.sob_count && b.sob_first < a.sob_first + a.sob_count {
            return Err(ValidationError::BadCtrl);
        }
        Ok([a, b])
    }

    pub fn words(&self, seq: u32) -> Result<[u32; 32], ValidationError> {
        self.validate(seq)?;
        let mut words = self.download().words(Role::Rx, seq)?;
        words[0] = DEVICE_LEASE_MAGIC;
        words[23..28].copy_from_slice(&[
            self.device_first,
            self.device_count,
            self.device_slot,
            self.device_initial,
            self.device_commands,
        ]);
        Ok(words)
    }

    /// Publish only the next sequence, with both streams already drained.
    pub fn revoke(seq: u32) -> Result<[u32; 32], ValidationError> {
        let mut words = StockLease::revoke(Role::Rx, seq)?;
        words[0] = DEVICE_LEASE_MAGIC;
        Ok(words)
    }

    /// Next copy/fill target. Pass the number of retired device commands
    /// only, excluding the independent D2H producer.
    pub fn device_completion(
        &self,
        seq: u32,
        retired: u32,
    ) -> Result<StockCompletion, ValidationError> {
        self.validate(seq)?;
        let mut target = self.local().completion(Role::Rx, seq, retired)?;
        target.receipt_sob += 1;
        Ok(target)
    }

    /// Validate all lanes against the appropriate stream and private
    /// receipt. The two counts are retired D2H and copy/fill commands.
    pub fn admit(
        &self,
        seq: u32,
        retired: [u32; 2],
        header: StockHeader,
        transfers: &[QueueTransfer],
    ) -> Result<StockCompletion, ValidationError> {
        let [_, local] = self.validate(seq)?;
        if header.flags >> 4 & 3 != DIR_DEV2DEV {
            return self
                .download()
                .admit(Role::Rx, seq, retired[0], header, transfers);
        }
        let mut base = header;
        base.flags &= !((DIR_DEV2DEV << 4) | (1 << 21));
        let mut batch = QueueBatch {
            hdr: base.normalized(Role::Rx)?,
            transfers: [QueueTransfer::default(); MAX_BATCH_COUNT],
        };
        batch.hdr.word1 = header.flags;
        if transfers.len() != batch.batch_count() {
            return Err(ValidationError::BadQueuePkt);
        }
        batch.transfers[..transfers.len()].copy_from_slice(transfers);
        let (sob, delta) = local.admit(Role::Rx, seq, 0, &batch)?;
        let target = self.device_completion(seq, retired[1])?;
        if sob != target.cg_sob || delta != 1 {
            return Err(ValidationError::BadAddr);
        }
        let fill = header.flags & (1 << 21) != 0;
        for (i, x) in transfers.iter().enumerate() {
            let n = x.transfer_size;
            if n == 0 || (fill && x.src() != u64::from_le_bytes([transfers[0].src() as u8; 8])) {
                return Err(ValidationError::BadQueuePkt);
            }
            for y in &transfers[..i] {
                let m = y.transfer_size;
                if spans_overlap(x.dst(), n, y.dst(), m)
                    || (!fill
                        && (spans_overlap(x.src(), n, y.dst(), m)
                            || spans_overlap(x.dst(), n, y.src(), m)))
                {
                    return Err(ValidationError::BadAddr);
                }
            }
        }
        Ok(target)
    }
}

const _: () = {
    assert!(size_of::<DeviceLease>() == 128);
    assert!(offset_of!(DeviceLease, magic) == 0);
    assert!(offset_of!(DeviceLease, seq) == 4);
    assert!(offset_of!(DeviceLease, role) == 8);
    assert!(offset_of!(DeviceLease, queue_mask) == 12);
    assert!(offset_of!(DeviceLease, hbm) == 16);
    assert!(offset_of!(DeviceLease, sram) == 32);
    assert!(offset_of!(DeviceLease, host) == 48);
    assert!(offset_of!(DeviceLease, sob_first) == 64);
    assert!(offset_of!(DeviceLease, sob_count) == 68);
    assert!(offset_of!(DeviceLease, receipt_first) == 72);
    assert!(offset_of!(DeviceLease, watchdog_mask) == 76);
    assert!(offset_of!(DeviceLease, first_slot) == 80);
    assert!(offset_of!(DeviceLease, initial) == 84);
    assert!(offset_of!(DeviceLease, commands) == 88);
    assert!(offset_of!(DeviceLease, device_first) == 92);
    assert!(offset_of!(DeviceLease, device_count) == 96);
    assert!(offset_of!(DeviceLease, device_slot) == 100);
    assert!(offset_of!(DeviceLease, device_initial) == 104);
    assert!(offset_of!(DeviceLease, device_commands) == 108);
    assert!(offset_of!(DeviceLease, reserved) == 112);
};
