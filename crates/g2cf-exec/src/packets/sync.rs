// SPDX-License-Identifier: MIT OR Apache-2.0
//! Gaudi 2 short SOB to CP4 fence synchronization. Register offsets use
//! the vendor sob_objs_regs.h and qman_regs.h layouts. A consumer needs
//! one private monitor each, including every engine in a broadcast group.

use super::{Group, PacketError, Result};
use g2cf_proto::network::sm2::{SOB_ADD_ONE, sob_add};

const SM0: u64 = 0x1000_007f_fc10_0000;
const DCORE_STRIDE: u64 = 0x20_0000;
const SOB_INCREMENT: u32 = SOB_ADD_ONE;

/// Two ordered phases of writes to the SCAL mapping for one Sync Manager.
/// Each pair contains a **word index** from `scal_sm_info_t.objs` and a value.
#[derive(Debug)]
pub struct MonitorPlan {
    configuration: Vec<(usize, u32)>,
    arms: Vec<(usize, u32)>,
}

impl MonitorPlan {
    /// Write and read back all configuration and payload words while idle.
    pub fn configuration(&self) -> &[(usize, u32)] {
        &self.configuration
    }

    /// Arm only after the full configuration has passed readback.
    pub fn arms(&self) -> &[(usize, u32)] {
        &self.arms
    }
}

/// A pair of exclusive SCAL pools on the same Sync Manager. Construct only
/// from verified so_pool_info and monitor_pool_info with equal SM indices. SCAL
/// reports the SM base in so_pool_info.
/// All indices passed to its methods are relative to the corresponding pool.
#[derive(Debug)]
pub struct SyncPool {
    sm: u64,
    first_sob: u32,
    sob_count: u32,
    first_monitor: u32,
    monitor_count: u32,
}

impl SyncPool {
    // Both complete pools fit one SM with no arithmetic wrap.
    pub fn new(
        sm: u64,
        first_sob: u32,
        sob_count: u32,
        first_monitor: u32,
        monitor_count: u32,
    ) -> Result<Self> {
        if !(0..4).any(|i| sm == SM0 + i * DCORE_STRIDE)
            || sob_count == 0
            || sob_count > 8192
            || first_sob > 8192 - sob_count
            || monitor_count == 0
            || monitor_count > 2048
            || first_monitor > 2048 - monitor_count
        {
            return Err(PacketError::Sync);
        }
        Ok(Self {
            sm,
            first_sob,
            sob_count,
            first_monitor,
            monitor_count,
        })
    }

    /// Absolute LBW address, suitable as a MSG_LONG destination.
    pub fn sob_address(&self, offset: u32) -> Result<u64> {
        if offset >= self.sob_count {
            return Err(PacketError::Sync);
        }
        Ok(self.sm + 4 * u64::from(self.first_sob + offset))
    }

    pub(super) const fn sm_base(&self) -> u64 {
        self.sm
    }

    pub(super) const fn first_sob(&self) -> u32 {
        self.first_sob
    }

    pub(super) const fn first_monitor(&self) -> u32 {
        self.first_monitor
    }

    /// Ordered producer notification from a static QMAN program, adding
    /// one credit after the engine barrier. Use descriptor signaling for
    /// a WD, whose commit runs later on the other hardware queue.
    pub fn signal(&self, offset: u32) -> Result<[u32; 4]> {
        let addr = self.sob_address(offset)?;
        Ok(message(addr, SOB_INCREMENT))
    }

    pub(super) fn arm_message(&self, plan: &MonitorPlan, engine: usize) -> [u32; 4] {
        let (word, data) = plan.arms[engine];
        message(self.sm + 4 * word as u64, data)
    }

    /// Like [`Self::arm_message`] without an engine barrier (`MB=1, EB=0`).
    /// Used only inside a multi-WD MME list after any earlier arm on this CP's
    /// private monitor row has been retired by `qman_fence3()`, so the CP can
    /// arm and wait for a separate engine group's SOB while an earlier MME WD
    /// runs in a shadow slot.
    pub(super) fn arm_message_nowait(&self, plan: &MonitorPlan, engine: usize) -> [u32; 4] {
        let (word, data) = plan.arms[engine];
        message_nowait(self.sm + 4 * word as u64, data)
    }

    // Tier B SCAL SobG2::buildVal: bit 31 selects add, and the entire
    // low half is a signed two's-complement operand. No long-SOB mode.
    // Only after the corresponding private monitor fence has retired.
    pub(super) fn adjust_after_wait(&self, offset: u32, delta: i16) -> Result<[u32; 4]> {
        let word = sob_add(delta).map_err(|_| PacketError::Sync)?;
        Ok(message_nowait(self.sob_address(offset)?, word))
    }

    /// Configure one private monitor to add one to a distinct short SOB.
    /// The owner must verify both counters are idle before programming the
    /// returned words. The scheduler owns the separate ARM and target.
    pub fn receipt_configuration(
        &self,
        source: u32,
        row: u32,
        destination: u32,
    ) -> Result<[(usize, u32); 4]> {
        if row >= self.monitor_count || source == destination {
            return Err(PacketError::Sync);
        }
        self.sob_address(source)?;
        Ok(monitor_words(
            (self.first_monitor + row) as usize,
            self.first_sob + source,
            self.sob_address(destination)?,
            SOB_INCREMENT,
        ))
    }

    /// Plan one monitor per consumer for a short SOB reaching `target`.
    /// With `None`, every consumer must execute one [qman_fence3]. With
    /// `Some(offset)`, all monitors increment the same diagnostic SOB,
    /// which must differ from the watched SOB.
    /// All SOB and monitor arguments are relative to the exclusive pools.
    /// The caller must check that the SOBs are zero before arming and keep
    /// the resources idle until configured, then owned through completion.
    pub fn monitor_plan(
        &self,
        sob: u32,
        first_monitor: u32,
        target: u32,
        consumers: Group,
        diagnostic_sob: Option<u32>,
    ) -> Result<MonitorPlan> {
        let count = consumers.engines();
        // Reserve exactly one monitor for each consumer.
        if target == 0
            || target > 0x7fff
            || count > self.monitor_count
            || first_monitor > self.monitor_count - count
            || diagnostic_sob == Some(sob)
        {
            return Err(PacketError::Sync);
        }
        self.sob_address(sob)?;
        let diagnostic = diagnostic_sob.map(|s| self.sob_address(s)).transpose()?;
        let id = self.first_sob + sob;
        // MSB_SID extends the low 8 group bits. Cleared mask bits
        // participate. SOP=0 tests >= so no producer increment is lost.
        let mask = 0xff ^ (1 << (id & 7));
        let arm = ((id >> 3) & 0xff) | (mask << 8) | (target << 17);
        let mut configuration = Vec::with_capacity(4 * count as usize);
        let mut arms = Vec::with_capacity(count as usize);
        for i in 0..count {
            let row = (self.first_monitor + first_monitor + i) as usize;
            let fence = fence_address(consumers, i);
            let (dst, data) = match diagnostic {
                Some(addr) => (addr, SOB_INCREMENT),
                None => (fence, 1),
            };
            configuration.extend(monitor_words(row, id, dst, data));
            arms.push((0xe000 / 4 + row, arm));
        }
        Ok(MonitorPlan {
            configuration,
            arms,
        })
    }
}

fn monitor_words(row: usize, id: u32, dst: u64, data: u32) -> [(usize, u32); 4] {
    [
        (0x10000 / 4 + row, (id >> 11) << 16),
        (0x8000 / 4 + row, dst as u32),
        (0xa000 / 4 + row, (dst >> 32) as u32),
        (0xc000 / 4 + row, data),
    ]
}

pub(super) fn fence_address(group: Group, i: u32) -> u64 {
    debug_assert!(i < group.engines());
    // DCORE{0,2}_MME_QM and DCORE{0..3}_TPC{0..5}_QM.
    match group {
        Group::Mme => 0x1000_007f_fc0c_a2dc + u64::from(2 * i) * DCORE_STRIDE,
        // Tier B dcore{0,1,2}_edma{0,1}_qm_regs.h, CP_FENCE3_RDATA_4.
        // Stock compute_edma order D0.0, D0.1, D1.0, D1.1, D2.0.
        Group::Edma => {
            0x1000_007f_fc1c_a2dc + u64::from(i / 2) * DCORE_STRIDE + u64::from(i % 2) * 0x1_0000
        }
        Group::Tpc => {
            0x1000_007f_fc00_a2dc + u64::from(i / 6) * DCORE_STRIDE + u64::from(i % 6) * 0x1_0000
        }
    }
}

pub(super) fn message(addr: u64, value: u32) -> [u32; 4] {
    [
        value,
        (3 << 24) | (1 << 29) | (1 << 31),
        addr as u32,
        (addr >> 32) as u32,
    ]
}

pub(super) fn message_nowait(addr: u64, value: u32) -> [u32; 4] {
    [
        value,
        (3 << 24) | (1 << 31),
        addr as u32,
        (addr >> 32) as u32,
    ]
}

/// Wait for one credit on CP4 fence 3, then consume it. IDs 0, 1 and 2
/// belong to firmware synchronization, back-to-back and compiler use.
/// FENCE_CFG_ID is in the first word. `CTL[4:0]` is the predicate.
pub const fn qman_fence3() -> [u32; 2] {
    [(3 << 30) | (1 << 16) | 1, 8 << 24]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_receipt_needs_only_one_monitor() {
        let pool = SyncPool::new(SM0, 2047, 5, 2047, 1).unwrap();
        let dst = SM0 + 4 * 2051;
        assert_eq!(
            pool.receipt_configuration(1, 0, 4).unwrap(),
            [
                (0x4000 + 2047, 1 << 16),
                (0x2000 + 2047, dst as u32),
                (0x2800 + 2047, (dst >> 32) as u32),
                (0x3000 + 2047, 0x8000_0001)
            ]
        );
        for (src, row, dst) in [(1, 1, 4), (1, 0, 1), (5, 0, 4), (1, 0, 5)] {
            assert!(pool.receipt_configuration(src, row, dst).is_err());
        }
    }
}
