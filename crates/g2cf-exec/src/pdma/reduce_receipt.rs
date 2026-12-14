// SPDX-License-Identifier: MIT OR Apache-2.0
//! Single-descriptor H2D FP32 ADD trial and software reference.
//!
//! The ADD image waits for DMA WRCOMP before queuing a register clear
//! followed by a separate SOB message. These receipts establish order.
//! Only independent readback can test the arithmetic and a subsequent
//! plain copy can establish the effect of restoring the register.

use super::{ControlPublication, RingBuilder, RingFlight};
use g2cf_proto::pdma::{
    self, Ctrl, Desc, Direction, PdmaWindow, Ring, Role, ValidationError, hbm_span_valid,
    host_span_valid,
};

/// Canonical Gaudi 2 HBW reduction NaN bit pattern (Tier B `fs_fma.cpp`).
pub const FP32_DEFAULT_NAN: u32 = 0x7FFF_FFFF;

/// Direct RX plus an opt-in experimental TX. Only the TX image changes.
pub const OVERRIDE_TX_RECEIPT_JSON: &str = include_str!("../../pdma_tx_receipt.json");

/// Characteristics of the software reference, independent of device results.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Fp32CornerFlags {
    pub denormal_ftz: bool,
    pub canonical_nan: bool,
    pub signed_zero_pair: bool,
}

#[inline]
fn ftz_fp32(bits: u32, flags: &mut Fp32CornerFlags) -> u32 {
    let exp = (bits >> 23) & 0xFF;
    let frac = bits & 0x007F_FFFF;
    if exp == 0 && frac != 0 {
        flags.denormal_ftz = true;
        bits & 0x8000_0000
    } else {
        bits
    }
}

#[inline]
fn is_nan_fp32(bits: u32) -> bool {
    ((bits >> 23) & 0xFF) == 0xFF && (bits & 0x007F_FFFF) != 0
}

/// Expected Gaudi 2 HBW FP32 ADD (`dst_old + src_incoming`, RNE, `DNORM_FTZ=1`,
/// canonical `DEFAULT_NAN = 0x7FFF_FFFF`; Tier B `coral-sim/fs_fma.cpp`).
pub fn fp32_add_gaudi2(dst_old_bits: u32, src_in_bits: u32) -> (u32, Fp32CornerFlags) {
    let mut flags = Fp32CornerFlags::default();
    let a = ftz_fp32(dst_old_bits, &mut flags);
    let b = ftz_fp32(src_in_bits, &mut flags);
    if is_nan_fp32(a) || is_nan_fp32(b) {
        flags.canonical_nan = true;
        return (FP32_DEFAULT_NAN, flags);
    }
    let a_zero = (a & 0x7FFF_FFFF) == 0;
    let b_zero = (b & 0x7FFF_FFFF) == 0;
    if a_zero && b_zero && ((a ^ b) & 0x8000_0000) != 0 {
        flags.signed_zero_pair = true;
    }
    let sum = f32::from_bits(a) + f32::from_bits(b);
    let raw = sum.to_bits();
    if is_nan_fp32(raw) {
        flags.canonical_nan = true;
        return (FP32_DEFAULT_NAN, flags);
    }
    (ftz_fp32(raw, &mut flags), flags)
}

/// Apply the reference addition elementwise over little-endian 4-byte slices.
pub fn fp32_add_buffer(
    dst_old: &[u8],
    src_in: &[u8],
) -> Result<(Vec<u8>, Fp32CornerFlags), String> {
    if dst_old.len() != src_in.len() || dst_old.is_empty() || !dst_old.len().is_multiple_of(4) {
        return Err("FP32 ADD requires equal non-empty 4-byte-aligned buffers".into());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(dst_old.len())
        .map_err(|e| e.to_string())?;
    let mut all = Fp32CornerFlags::default();
    for (d, s) in dst_old.chunks_exact(4).zip(src_in.chunks_exact(4)) {
        let a = u32::from_le_bytes(d.try_into().map_err(|_| "partial FP32 lane")?);
        let b = u32::from_le_bytes(s.try_into().map_err(|_| "partial FP32 lane")?);
        let (res, f) = fp32_add_gaudi2(a, b);
        all.denormal_ftz |= f.denormal_ftz;
        all.canonical_nan |= f.canonical_nan;
        all.signed_zero_pair |= f.signed_zero_pair;
        out.extend_from_slice(&res.to_le_bytes());
    }
    Ok((out, all))
}

/// Bounded owner geometry for a three-phase plain-before / single-fragment
/// receipt-ordered FP32-ADD / plain-after trial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundedReceiptTrialLayout {
    pub host_base: u64,
    pub hbm_base: u64,
    pub total_bytes: u32,
    pub target_offset: u32,
    pub target_bytes: u32,
    pub after_offset: u32,
    pub after_bytes: u32,
    pub alignment: u32,
    pub comp_sob: u32,
    pub clear_sob: u32,
    pub ring_core_addr: u32,
}

impl BoundedReceiptTrialLayout {
    pub fn validate(&self) -> Result<(), ValidationError> {
        if self.alignment < 4
            || self.alignment > pdma::MAX_WINDOW_ALIGN
            || !self.alignment.is_power_of_two()
            || !pdma::ring_core_addr_valid(self.ring_core_addr)
            || self.comp_sob >= pdma::SOB_MAX
            || self.clear_sob >= pdma::SOB_MAX
            || self.comp_sob == self.clear_sob
            || self.total_bytes == 0
            || self.target_bytes == 0
            || self.after_bytes == 0
        {
            return Err(ValidationError::BadCtrl);
        }
        let host = PdmaWindow {
            base: self.host_base,
            bytes: self.total_bytes,
            alignment: self.alignment,
        };
        let hbm = PdmaWindow {
            base: self.hbm_base,
            bytes: self.total_bytes,
            alignment: self.alignment,
        };
        if !host_span_valid(self.host_base, self.total_bytes)
            || !hbm_span_valid(self.hbm_base, self.total_bytes)
            || !host.valid(pdma::WIN_HOST)
            || !hbm.valid(pdma::WIN_HBM)
        {
            return Err(ValidationError::BadAddr);
        }
        let target_end = self
            .target_offset
            .checked_add(self.target_bytes)
            .ok_or(ValidationError::BadAddr)?;
        let after_end = self
            .after_offset
            .checked_add(self.after_bytes)
            .ok_or(ValidationError::BadAddr)?;
        // Keep an untouched prefix, gap between writes and trailing guard.
        if self.target_offset == 0
            || target_end >= self.after_offset
            || after_end >= self.total_bytes
        {
            return Err(ValidationError::BadAddr);
        }
        if !host.contains(
            self.host_base + u64::from(self.target_offset),
            self.target_bytes,
        ) || !hbm.contains(
            self.hbm_base + u64::from(self.target_offset),
            self.target_bytes,
        ) || !host.contains(
            self.host_base + u64::from(self.after_offset),
            self.after_bytes,
        ) || !hbm.contains(
            self.hbm_base + u64::from(self.after_offset),
            self.after_bytes,
        ) {
            return Err(ValidationError::BadAddr);
        }
        Ok(())
    }

    /// Seed the entire buffer (guards + target + after-canary).
    pub fn build_plain_before(
        &self,
        seq: u32,
    ) -> Result<(Ring, ControlPublication), ValidationError> {
        self.validate()?;
        let ring = RingBuilder::new(Role::Tx, seq)
            .host_window(self.host_base, self.total_bytes, self.alignment)
            .hbm_window(self.hbm_base, self.total_bytes, self.alignment)
            .chunk_bytes(0)
            .push(Desc {
                src: self.host_base,
                dst: self.hbm_base,
                bytes: self.total_bytes,
                flags: Desc::make_flags(Direction::Host2Dev, false, false, 0),
                sob: self.comp_sob,
                delta: 1,
            })?
            .build_tx_reduce_receipt()?;
        let cmd = ControlPublication::ring_submit(seq, self.ring_core_addr, 0)?;
        Ok((ring, cmd))
    }

    /// One single-fragment TX H2D HBM-only FP32 ADD descriptor on
    /// `[target_offset .. target_end)` with fresh `comp_sob` + `clear_sob`.
    pub fn build_reduce_fp32_add(
        &self,
        seq: u32,
    ) -> Result<(Ring, ControlPublication), ValidationError> {
        self.validate()?;
        let ring = RingBuilder::new(Role::Tx, seq)
            .host_window(self.host_base, self.total_bytes, self.alignment)
            .hbm_window(self.hbm_base, self.total_bytes, self.alignment)
            .initial_sob(0)
            .chunk_bytes(0)
            .clear_sob(self.clear_sob)
            .push(Desc {
                src: self.host_base + u64::from(self.target_offset),
                dst: self.hbm_base + u64::from(self.target_offset),
                bytes: self.target_bytes,
                flags: Desc::make_reduce_fp32_add_flags(false, 0),
                sob: self.comp_sob,
                delta: 1,
            })?
            .build_tx_reduce_receipt()?;
        let cmd = ControlPublication::ring_submit(seq, self.ring_core_addr, 0)?;
        Ok((ring, cmd))
    }

    /// After ADD, overwrite `[after_offset .. after_end)`
    /// (seeded to non-zero finite FP32 in Phase 1) to prove zero sticky `0xB810` leak.
    pub fn build_plain_after(
        &self,
        seq: u32,
    ) -> Result<(Ring, ControlPublication), ValidationError> {
        self.validate()?;
        let ring = RingBuilder::new(Role::Tx, seq)
            .host_window(self.host_base, self.total_bytes, self.alignment)
            .hbm_window(self.hbm_base, self.total_bytes, self.alignment)
            .chunk_bytes(0)
            .push(Desc {
                src: self.host_base + u64::from(self.after_offset),
                dst: self.hbm_base + u64::from(self.after_offset),
                bytes: self.after_bytes,
                flags: Desc::make_flags(Direction::Host2Dev, false, false, 0),
                sob: self.comp_sob,
                delta: 1,
            })?
            .build_tx_reduce_receipt()?;
        let cmd = ControlPublication::ring_submit(seq, self.ring_core_addr, 0)?;
        Ok((ring, cmd))
    }

    /// Track exactly one of this layout's three commands on the opted-in TX.
    /// A descriptor in a different valid allocation does not belong to this trial.
    pub fn track_flight(
        &self,
        before: &Ctrl,
        ring: &Ring,
        cmd: ControlPublication,
    ) -> Result<RingFlight, ValidationError> {
        let (bound, publication) = if ring.entry[0].is_reduce_fp32_add() {
            self.build_reduce_fp32_add(ring.seq)?
        } else if ring.entry[0].src == self.host_base {
            self.build_plain_before(ring.seq)?
        } else {
            self.build_plain_after(ring.seq)?
        };
        if publication != cmd || bound != *ring {
            return Err(ValidationError::BadCtrl);
        }
        RingFlight::from_tx_reduce_receipt_publication(before, ring, cmd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdma::Retirement;

    fn sample_layout() -> BoundedReceiptTrialLayout {
        BoundedReceiptTrialLayout {
            host_base: pdma::HOST_VA_BASE + 0x10_0000,
            hbm_base: pdma::HBM_USER_BASE + 0x20_0000,
            total_bytes: 20480,
            target_offset: 4096,
            target_bytes: 4096,
            after_offset: 12288,
            after_bytes: 4096,
            alignment: 128,
            comp_sob: 2 * 8192 + 519,
            clear_sob: 2 * 8192 + 518,
            ring_core_addr: 0x9000_1000,
        }
    }

    #[test]
    fn fp32_add_oracle_matches_tier_b_ftz_and_default_nan() {
        let (sum, f) = fp32_add_gaudi2(1.5f32.to_bits(), 2.25f32.to_bits());
        assert_eq!(f32::from_bits(sum), 3.75);
        assert_eq!(f, Fp32CornerFlags::default());

        let (sum, f) = fp32_add_gaudi2(0x0000_0001, 1.0f32.to_bits());
        assert_eq!(sum, 1.0f32.to_bits());
        assert!(f.denormal_ftz);

        let (sum, f) = fp32_add_gaudi2(0x7FC0_0001, 2.0f32.to_bits());
        assert_eq!(sum, FP32_DEFAULT_NAN);
        assert!(f.canonical_nan);

        let (sum, f) = fp32_add_gaudi2(f32::INFINITY.to_bits(), f32::NEG_INFINITY.to_bits());
        assert_eq!(sum, FP32_DEFAULT_NAN);
        assert!(f.canonical_nan);

        let (sum, f) = fp32_add_gaudi2(0x0000_0000, 0x8000_0000);
        assert_eq!(sum, 0x0000_0000);
        assert!(f.signed_zero_pair);

        let (sum, _) = fp32_add_gaudi2(0x8000_0000, 0x8000_0000);
        assert_eq!(sum, 0x8000_0000);
    }

    #[test]
    fn two_sob_receipt_transitions_and_caps_isolation() {
        let layout = sample_layout();
        let comp = layout.comp_sob;
        let clear = layout.clear_sob;
        let ready = Ctrl {
            magic: pdma::MAGIC,
            abi: pdma::ABI,
            caps: pdma::TX_REDUCE_RECEIPT_CAPS,
            state: pdma::STATE_READY,
            arc: pdma::ARC_TX,
            role: pdma::ROLE_TX,
            queue_count: pdma::TX_MAX_QUEUES,
            ..Ctrl::default()
        };

        // The same valid generation in a different allocation or receipt
        // pair must fail against this layout before any publication.
        let (ring, cmd) = layout.build_reduce_fp32_add(1).unwrap();
        assert!(layout.track_flight(&ready, &ring, cmd).is_ok());
        for other in [
            BoundedReceiptTrialLayout {
                ring_core_addr: 0x9000_4000,
                ..layout
            },
            BoundedReceiptTrialLayout {
                host_base: layout.host_base + 65536,
                ..layout
            },
            BoundedReceiptTrialLayout {
                hbm_base: layout.hbm_base + 65536,
                ..layout
            },
            BoundedReceiptTrialLayout {
                comp_sob: comp - 2,
                ..layout
            },
            BoundedReceiptTrialLayout {
                clear_sob: clear - 2,
                ..layout
            },
            BoundedReceiptTrialLayout {
                target_bytes: 128,
                ..layout
            },
        ] {
            let (r, c) = other.build_reduce_fp32_add(1).unwrap();
            assert!(other.track_flight(&ready, &r, c).is_ok());
            assert_eq!(
                layout.track_flight(&ready, &r, c),
                Err(ValidationError::BadCtrl)
            );
        }
        // Other capabilities must fail even for the seeding step.
        for wrong_caps in [pdma::TX_CAPS, 0x9FE, pdma::RX_CAPS, Role::Tx.stock_caps()] {
            let wrong = Ctrl {
                caps: wrong_caps,
                ..ready
            };
            let (r1, c1) = layout.build_plain_before(1).unwrap();
            assert_eq!(
                layout.track_flight(&wrong, &r1, c1),
                Err(ValidationError::BadCtrl)
            );
        }
        let (r1, c1) = layout.build_plain_before(1).unwrap();
        assert_eq!(
            RingFlight::from_publication(Role::Tx, &ready, &r1, c1),
            Err(ValidationError::BadCtrl)
        );

        // Phase 1: Plain copy BEFORE (single SOB comp_sob)
        let f1 = layout.track_flight(&ready, &r1, c1).unwrap();
        assert_eq!(f1.clear_sob(), None);
        let after1 = Ctrl {
            seq: 1,
            ack: 1,
            mode: pdma::MODE_RING,
            ring_addr: c1.ring_addr,
            ring_bytes: c1.ring_bytes,
            issued_chunks: 1,
            completed_ops: 1,
            last_sob: comp,
            last_bytes: 20480,
            last_source: 0x0101,
            ..ready
        };
        assert_eq!(
            f1.confirm_receipt(&after1, comp, 1, &after1)
                .unwrap()
                .status,
            Retirement::RetiredClean {
                completed_ops: 1,
                issued_chunks: 1,
            }
        );

        // Phase 2: Receipt-ordered single-fragment FP32 ADD (BOTH comp_sob AND clear_sob)
        let (r2, c2) = layout.build_reduce_fp32_add(2).unwrap();
        let f2 = layout.track_flight(&after1, &r2, c2).unwrap();
        assert_eq!(f2.clear_sob(), Some(clear));
        let after2 = Ctrl {
            seq: 2,
            ack: 2,
            issued_chunks: 2,
            completed_ops: 2,
            last_bytes: 4096,
            last_source: 0x0104,
            ..after1
        };
        // Single-SOB confirm_receipt MUST refuse a reduction flight!
        assert_eq!(f2.confirm_receipt(&after2, comp, 1, &after2), None);
        // Missing clear receipt (comp=1, clear=0) MUST NOT retire!
        assert_eq!(
            f2.confirm_reduce_receipt(&after2, comp, 1, clear, 0, &after2),
            None
        );
        // Missing DMA WRCOMP (comp=0, clear=1) MUST NOT retire!
        assert_eq!(
            f2.confirm_reduce_receipt(&after2, comp, 0, clear, 1, &after2),
            None
        );
        // Overshoot on either SOB MUST NOT retire!
        assert_eq!(
            f2.confirm_reduce_receipt(&after2, comp, 2, clear, 1, &after2),
            None
        );
        assert_eq!(
            f2.confirm_reduce_receipt(&after2, comp, 1, clear, 2, &after2),
            None
        );
        // Swapped SOB IDs MUST NOT retire!
        assert_eq!(
            f2.confirm_reduce_receipt(&after2, clear, 1, comp, 1, &after2),
            None
        );
        // Exact both-SOB confirmation retires clean!
        assert_eq!(
            f2.confirm_reduce_receipt(&after2, comp, 1, clear, 1, &after2)
                .unwrap()
                .status,
            Retirement::RetiredClean {
                completed_ops: 1,
                issued_chunks: 1,
            }
        );

        // Phase 3: Plain copy AFTER
        let (r3, c3) = layout.build_plain_after(3).unwrap();
        let f3 = layout.track_flight(&after2, &r3, c3).unwrap();
        let after3 = Ctrl {
            seq: 3,
            ack: 3,
            issued_chunks: 3,
            completed_ops: 3,
            last_bytes: 4096,
            last_source: 0x0101,
            ..after2
        };
        assert_eq!(
            f3.confirm_receipt(&after3, comp, 1, &after3)
                .unwrap()
                .status,
            Retirement::RetiredClean {
                completed_ops: 1,
                issued_chunks: 1,
            }
        );
    }

    #[test]
    fn override_replaces_only_direct_tx() {
        assert_eq!(
            OVERRIDE_TX_RECEIPT_JSON,
            super::super::OVERRIDE_BOTH_JSON.replace(
                "\"eng_g2cf_pdma_tx\"",
                "\"eng_g2cf_pdma_tx_reduce_fp32_add_receipt\""
            )
        );
    }
}
