//! Optional Mode 3 layout for static A and C bindings and strided weight banks.
//! Check both live cores, the complete table, and the audited templates before
//! publishing. The ARC snapshots the table during configuration. Only the
//! little-endian route words can change under a producer SOB.

use super::*;

pub const COMPACT_MAX_RUNS: u32 = 512;
pub const COMPACT_RUN_BYTES: usize = 64;
pub const COMPACT_SLOT_BYTES: usize = 4;
pub const COMPACT_FP8: u32 = 1;
pub const COMPACT_PASSTHROUGH: u32 = 2;
/// Interpret the first three reserved words as physical element pitches.
pub const COMPACT_PITCHED: u32 = 4;
/// B has N physical rows of K. Requires [`COMPACT_PITCHED`] and [`COMPACT_FP8`].
pub const COMPACT_TRANS_B: u32 = 8;
pub const COMPACT_ROWS_SHIFT: u32 = 16;
pub const COMPACT_ID_MASK: u32 = 0xffff;

/// One nonempty interval of the slot array. The first interval starts at
/// zero. Subsequent intervals begin at the preceding exclusive end.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct G2cfMmeCompactRun {
    /// Per-engine base of matrix zero.
    pub b: [u64; 2],
    pub end: u32,
    /// Number of matrices in each bank, up to 65,536.
    pub count: u32,
    pub stride_bytes: u32,
    pub k: u32,
    pub n: u32,
    /// Maximum allowed height, no larger than the static template.
    pub max_rows: u32,
    /// BF16 (zero), [`COMPACT_FP8`] or canonical [`COMPACT_PASSTHROUGH`].
    /// A routed run may opt into [`COMPACT_PITCHED`] and [`COMPACT_TRANS_B`].
    pub flags: u32,
    pub fp8_bias: u32,
    /// With [`COMPACT_PITCHED`], [lda, ldb, ldc, 0] in elements.
    /// Otherwise all four words must be zero.
    pub reserved: [u32; 4],
}

/// One aligned word per descriptor. Zero requests a null completion in a
/// routed run. A passthrough run requires a zero word and executes normally.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct G2cfMmeCompactSlot {
    pub expert_id: u16,
    pub m_rows: u16,
}

const _: () = {
    assert!(size_of::<G2cfMmeCompactRun>() == COMPACT_RUN_BYTES);
    assert!(offset_of!(G2cfMmeCompactRun, b) == 0);
    assert!(offset_of!(G2cfMmeCompactRun, end) == 16);
    assert!(offset_of!(G2cfMmeCompactRun, count) == 20);
    assert!(offset_of!(G2cfMmeCompactRun, stride_bytes) == 24);
    assert!(offset_of!(G2cfMmeCompactRun, k) == 28);
    assert!(offset_of!(G2cfMmeCompactRun, n) == 32);
    assert!(offset_of!(G2cfMmeCompactRun, max_rows) == 36);
    assert!(offset_of!(G2cfMmeCompactRun, flags) == 40);
    assert!(offset_of!(G2cfMmeCompactRun, fp8_bias) == 44);
    assert!(offset_of!(G2cfMmeCompactRun, reserved) == 48);
    assert!(size_of::<G2cfMmeCompactSlot>() == COMPACT_SLOT_BYTES);
    assert!(offset_of!(G2cfMmeCompactSlot, expert_id) == 0);
    assert!(offset_of!(G2cfMmeCompactSlot, m_rows) == 2);
};

impl G2cfMmeCompactRun {
    pub fn passthrough(end: u32) -> Self {
        Self {
            end,
            flags: COMPACT_PASSTHROUGH,
            ..Self::default()
        }
    }

    pub fn to_le_bytes(&self) -> [u8; COMPACT_RUN_BYTES] {
        let mut bytes = [0; COMPACT_RUN_BYTES];
        write_u64_le(&mut bytes, 0, self.b[0]);
        write_u64_le(&mut bytes, 8, self.b[1]);
        let fields = [
            self.end,
            self.count,
            self.stride_bytes,
            self.k,
            self.n,
            self.max_rows,
            self.flags,
            self.fp8_bias,
        ];
        for (i, field) in fields.iter().chain(&self.reserved).enumerate() {
            write_u32_le(&mut bytes, 16 + 4 * i, *field);
        }
        bytes
    }

    pub fn from_le_bytes(src: &[u8]) -> Result<Self, ProtoError> {
        if src.len() < COMPACT_RUN_BYTES {
            return Err(ProtoError::BufferTooSmall {
                expected: COMPACT_RUN_BYTES,
                actual: src.len(),
            });
        }
        Ok(Self {
            b: [read_u64_le(src, 0), read_u64_le(src, 8)],
            end: read_u32_le(src, 16),
            count: read_u32_le(src, 20),
            stride_bytes: read_u32_le(src, 24),
            k: read_u32_le(src, 28),
            n: read_u32_le(src, 32),
            max_rows: read_u32_le(src, 36),
            flags: read_u32_le(src, 40),
            fp8_bias: read_u32_le(src, 44),
            reserved: core::array::from_fn(|i| read_u32_le(src, 48 + i * 4)),
        })
    }

    /// Verify the static bindings for a routed descriptor. The caller audits
    /// the actual K, N, precision, pitches, tiling and allocation ownership.
    pub fn validate_template(&self, a: [u64; 2], c: [u64; 2], rows: u32) -> Result<(), u32> {
        if rows < self.max_rows || self.flags == COMPACT_PASSTHROUGH {
            return Err(FAULT_BAD_BUCKET);
        }
        validate_expert_v2(&G2cfMmeExpertV2 {
            a,
            b: self.b,
            c,
            k: self.k,
            n: self.n,
            capacity: rows,
            flags: self.flags,
        })
    }

    /// Check the actual static pitches, both weight banks and complete A/C
    /// subviews. Static descriptor operands may be in either data aperture.
    /// Supply only the capability bits observed on both live ARCs.
    pub fn validate_template_with_caps(
        &self,
        a: [u64; 2],
        c: [u64; 2],
        rows: u32,
        caps: u32,
    ) -> Result<(), u32> {
        if caps & CAP_ALL != CAP_ALL {
            return Err(FAULT_BAD_MODE);
        }
        self.validate(caps)?;
        if self.flags == COMPACT_PASSTHROUGH
            || !(self.max_rows..=G2CF_MME_MAX_DIM_V2).contains(&rows)
        {
            return Err(FAULT_BAD_BUCKET);
        }
        let [lda, _, ldc] = self.pitches();
        let input = if self.flags & COMPACT_FP8 != 0 { 1 } else { 2 };
        let used = |pitch, width| u64::from(rows - 1) * u64::from(pitch) + u64::from(width);
        for i in 0..2 {
            if !v2::operand_span_ok(a[i], used(lda, self.k), input, true)
                || !v2::operand_span_ok(c[i], used(ldc, self.n), 2, true)
            {
                return Err(FAULT_BAD_ENTRY_ADDR);
            }
        }
        Ok(())
    }

    fn pitches(&self) -> [u32; 3] {
        if self.flags & COMPACT_PITCHED == 0 {
            [self.k, self.n, self.n]
        } else {
            let [a, b, c, _] = self.reserved;
            [a, b, c]
        }
    }

    fn validate(&self, caps: u32) -> Result<(), u32> {
        if self.flags == COMPACT_PASSTHROUGH {
            return if *self == Self::passthrough(self.end) {
                Ok(())
            } else {
                Err(FAULT_BAD_BUCKET)
            };
        }
        if !(1..=G2CF_MME_TABLE_MAX_ENTRIES).contains(&self.count)
            || !(1..=G2CF_MME_MAX_DIM_V2).contains(&self.k)
            || !(1..=G2CF_MME_MAX_DIM_V2).contains(&self.n)
            || !(1..=G2CF_MME_MAX_ROWS_V2).contains(&self.max_rows)
        {
            return Err(FAULT_BAD_BUCKET);
        }
        let fp8 = self.flags & COMPACT_FP8 != 0;
        let trans_b = self.flags & COMPACT_TRANS_B != 0;
        let (height, columns) = if trans_b {
            (self.n, self.k)
        } else {
            (self.k, self.n)
        };
        let [lda, ldb, ldc] = self.pitches();
        if self.flags & COMPACT_PITCHED != 0 {
            // Match compact_view_bytes() and the normalized DCCM row clips.
            if caps & CAP_COMPACT_PITCHES == 0
                || self.flags & !(COMPACT_PITCHED | COMPACT_TRANS_B | COMPACT_FP8) != 0
                || (trans_b && !fp8)
                || self.k > 8192
                || !self.k.is_multiple_of(if fp8 { 128 } else { 64 })
                || self.n > 4096
                || self.max_rows
                    > if caps & CAP_COMPACT_ROWS_128 != 0 {
                        128
                    } else {
                        64
                    }
                || lda < self.k
                || ldb < columns
                || ldc < self.n
                || [lda, ldb, ldc].iter().any(|&v| v > G2CF_MME_MAX_DIM_V2)
                || self.reserved[3] != 0
            {
                return Err(FAULT_BAD_BUCKET);
            }
        } else if self.flags > COMPACT_FP8 || self.reserved != [0; 4] {
            return Err(FAULT_BAD_BUCKET);
        }
        if fp8 {
            v2::validate_bias(self.fp8_bias)?;
        } else if self.fp8_bias != 0 {
            return Err(FAULT_BAD_BIAS);
        }
        let width = if fp8 { 1 } else { 2 };
        let matrix = (u64::from(height - 1) * u64::from(ldb) + u64::from(columns)) * width;
        let stride = u64::from(self.stride_bytes);
        let span = u64::from(self.count - 1) * stride + matrix;
        if stride < matrix
            || stride & (width - 1) != 0
            || !self.b.iter().all(|&base| {
                v2::operand_span_ok(base, span / width, width, caps & CAP_COMPACT_SRAM_B != 0)
            })
        {
            return Err(FAULT_BAD_ENTRY_ADDR);
        }
        Ok(())
    }
}

impl G2cfMmeCompactSlot {
    pub fn to_le_bytes(&self) -> [u8; COMPACT_SLOT_BYTES] {
        (u32::from(self.expert_id) | (u32::from(self.m_rows) << COMPACT_ROWS_SHIFT)).to_le_bytes()
    }

    pub fn from_le_bytes(src: &[u8]) -> Result<Self, ProtoError> {
        if src.len() < COMPACT_SLOT_BYTES {
            return Err(ProtoError::BufferTooSmall {
                expected: COMPACT_SLOT_BYTES,
                actual: src.len(),
            });
        }
        let word = read_u32_le(src, 0);
        Ok(Self {
            expert_id: (word & COMPACT_ID_MASK) as u16,
            m_rows: (word >> COMPACT_ROWS_SHIFT) as u16,
        })
    }

    /// Check a dynamic word against its previously validated run.
    pub fn validate(&self, run: &G2cfMmeCompactRun) -> Result<(), u32> {
        if *self == Self::default() {
            return Ok(());
        }
        if self.m_rows == 0 || u32::from(self.m_rows) > run.max_rows {
            return Err(FAULT_BAD_BUCKET);
        }
        if u32::from(self.expert_id) >= run.count {
            return Err(FAULT_TABLE_OOB);
        }
        Ok(())
    }
}

/// Require both ARCs to support compact routing in addition to the V2 checks.
pub fn validate_compact_pair(cores: &[G2cfMmeCtrlV1; 2]) -> Result<(), u32> {
    validate_v2_pair(cores)?;
    let extensions =
        CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES | CAP_COMPACT_EARLY_END | CAP_COMPACT_ROWS_128;
    if cores.iter().any(|c| c.caps & CAP_COMPACT_BUCKETS == 0)
        || (cores[0].caps ^ cores[1].caps) & extensions != 0
    {
        return Err(FAULT_BAD_MODE);
    }
    Ok(())
}

/// Validate both banks and exact coverage of the complete slot array.
/// Set `table_entries` to `runs.len()` and `router_entries` to `slots`.
pub fn validate_compact_runs(runs: &[G2cfMmeCompactRun], slots: u32) -> Result<(), u32> {
    validate_compact_runs_with_caps(runs, slots, CAP_ALL)
}

/// As [`validate_compact_runs`], with extra bindings enabled only by the
/// intersection of both live capability masks. Pin the image separately.
pub fn validate_compact_runs_with_caps(
    runs: &[G2cfMmeCompactRun],
    slots: u32,
    caps: u32,
) -> Result<(), u32> {
    if caps & CAP_ALL != CAP_ALL {
        return Err(FAULT_BAD_MODE);
    }
    if runs.is_empty()
        || runs.len() > COMPACT_MAX_RUNS as usize
        || !(1..=G2CF_MME_ROUTER_MAX_ENTRIES).contains(&slots)
    {
        return Err(FAULT_TABLE_OOB);
    }
    let mut first = 0;
    for run in runs {
        if !(first < run.end && run.end <= slots) {
            return Err(FAULT_TABLE_OOB);
        }
        run.validate(caps)?;
        first = run.end;
    }
    if first != slots {
        return Err(FAULT_TABLE_OOB);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = (G2CF_HBM_VA_PREFIX_VAL as u64) << 32;
    const END: u64 = BASE + (1 << 40);

    fn bank() -> G2cfMmeCompactRun {
        G2cfMmeCompactRun {
            b: [BASE + 0xffff_8000, BASE + (5 << 32)],
            end: 4,
            count: 3,
            stride_bytes: 0x9000,
            k: 128,
            n: 256,
            max_rows: 8,
            flags: COMPACT_FP8,
            fp8_bias: 0xb7,
            ..Default::default()
        }
    }

    #[test]
    fn immutable_table_and_dynamic_word_are_little_endian() {
        let src = G2cfMmeCompactRun {
            reserved: [7, 0, 1, 2],
            ..bank()
        };
        let bytes = src.to_le_bytes();
        assert_eq!(&bytes[..8], &src.b[0].to_le_bytes());
        assert_eq!(&bytes[8..16], &src.b[1].to_le_bytes());
        let fields = [4, 3, 0x9000, 128, 256, 8, 1, 0xb7, 7, 0, 1, 2];
        for (i, field) in fields.into_iter().enumerate() {
            assert_eq!(read_u32_le(&bytes, 16 + 4 * i), field);
        }
        assert_eq!(G2cfMmeCompactRun::from_le_bytes(&bytes), Ok(src));
        assert!(G2cfMmeCompactRun::from_le_bytes(&bytes[..63]).is_err());
        let slot = G2cfMmeCompactSlot {
            expert_id: 0xabcd,
            m_rows: 0x345,
        };
        assert_eq!(slot.to_le_bytes(), [0xcd, 0xab, 0x45, 3]);
        assert_eq!(
            G2cfMmeCompactSlot::from_le_bytes(&slot.to_le_bytes()),
            Ok(slot)
        );
        assert!(G2cfMmeCompactSlot::from_le_bytes(&[0; 3]).is_err());
    }

    #[test]
    fn both_arcs_must_opt_in_and_legacy_v2_still_works() {
        let mut cores = core::array::from_fn(|i| G2cfMmeCtrlV1 {
            magic: G2CF_MME_MAGIC,
            abi_version: 1,
            state: STATE_RUN,
            caps: CAP_V2,
            arc_num: G2CF_MME_ARC_NUM_ENG0 + i as u32,
            engine_index: i as u32,
            ..Default::default()
        });
        assert_eq!(validate_v2_pair(&cores), Ok(()));
        assert_eq!(validate_compact_pair(&cores), Err(FAULT_BAD_MODE));
        for i in 0..2 {
            cores[i].caps = CAP_ALL;
            assert_eq!(validate_compact_pair(&cores), Err(FAULT_BAD_MODE));
            cores[i].caps = CAP_V2;
        }
        for core in &mut cores {
            core.caps |= CAP_COMPACT_BUCKETS;
        }
        assert_eq!(validate_compact_pair(&cores), Ok(()));
        for flag in [
            CAP_COMPACT_SRAM_B,
            CAP_COMPACT_PITCHES,
            CAP_COMPACT_EARLY_END,
            CAP_COMPACT_ROWS_128,
        ] {
            cores[0].caps |= flag;
            assert_eq!(validate_compact_pair(&cores), Err(FAULT_BAD_MODE));
            cores[1].caps |= flag;
            assert_eq!(validate_compact_pair(&cores), Ok(()));
        }
        cores[0].cfg_seq = 2;
        assert_eq!(validate_compact_pair(&cores), Err(FAULT_BAD_MODE));
        cores[0].ack_seq = 2;
        cores[1].fault_code = FAULT_BAD_BIAS;
        assert_eq!(validate_compact_pair(&cores), Err(FAULT_BAD_BIAS));
    }

    #[test]
    fn pitched_runs_above_64_rows_need_their_capability() {
        let base = CAP_ALL | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES;
        let run = |max_rows| G2cfMmeCompactRun {
            k: 1024,
            n: 1024,
            count: 1,
            stride_bytes: 2 << 20,
            max_rows,
            flags: COMPACT_PITCHED,
            fp8_bias: 0,
            reserved: [1088, 1024, 1024, 0],
            ..bank()
        };
        let check = |rows, caps| validate_compact_runs_with_caps(&[run(rows)], 4, caps);
        for rows in [1, 63, 64] {
            assert_eq!(check(rows, base), Ok(()));
            assert_eq!(check(rows, base | CAP_COMPACT_ROWS_128), Ok(()));
        }
        for rows in [65, 127, 128] {
            assert!(check(rows, base).is_err());
            assert_eq!(check(rows, base | CAP_COMPACT_ROWS_128), Ok(()));
        }
        assert!(check(129, base | CAP_COMPACT_ROWS_128).is_err());
        // The capability does not replace the pitch capability.
        assert!(check(128, CAP_ALL | CAP_COMPACT_ROWS_128).is_err());
        // A route word stays within the height of its run.
        let word = |m_rows| G2cfMmeCompactSlot {
            expert_id: 0,
            m_rows,
        };
        assert_eq!(word(128).validate(&run(128)), Ok(()));
        assert!(word(129).validate(&run(128)).is_err());
        assert!(word(65).validate(&run(64)).is_err());
        // Dense runs carry no limit of their own.
        let dense = G2cfMmeCompactRun {
            max_rows: 128,
            ..bank()
        };
        assert_eq!(validate_compact_runs(&[dense], 4), Ok(()));
    }

    #[test]
    fn early_end_extends_compact_lists_only() {
        let cfg = |mode, flags| G2cfMmeCtrlV1 {
            mode,
            flags,
            ..Default::default()
        };
        let refused = |mode, flags| validate_ctrl_config(&cfg(mode, flags)).is_err();
        assert!(refused(MODE_PASSTHROUGH, CTRL_FLAG_COMPACT_EARLY_END));
        assert!(refused(MODE_ROUTED, CTRL_FLAG_COMPACT_EARLY_END));
        assert!(refused(MODE_BUCKET_V2, CTRL_FLAG_COMPACT_EARLY_END));
        assert_eq!(
            validate_ctrl_config(&cfg(
                MODE_BUCKET_V2,
                CTRL_FLAG_COMPACT_BUCKETS | CTRL_FLAG_COMPACT_EARLY_END
            )),
            validate_ctrl_config(&cfg(MODE_BUCKET_V2, CTRL_FLAG_COMPACT_BUCKETS))
        );
        assert_eq!(
            CTRL_FLAG_COMPACT_EARLY_END & (CTRL_FLAG_COMPACT_BUCKETS | 0x1f),
            0
        );
    }

    #[test]
    fn sram_is_a_b_only_opt_in_on_either_arc() {
        use crate::mem_map::{SRAM_BASE_ADDR as S, SRAM_SIZE};
        let caps = CAP_ALL | CAP_COMPACT_SRAM_B;
        let r = G2cfMmeCompactRun {
            b: [S; 2],
            count: 3,
            stride_bytes: 1 << 24,
            k: 8192,
            n: 1024,
            flags: 0,
            fp8_bias: 0,
            ..bank()
        };
        assert_eq!(u64::from(r.count * r.stride_bytes), SRAM_SIZE);
        assert_eq!(validate_compact_runs(&[r], 4), Err(FAULT_BAD_ENTRY_ADDR));
        let check = |run| validate_compact_runs_with_caps(&[run], 4, caps);
        assert_eq!(check(r), Ok(()));
        assert_eq!(
            r.validate_template([BASE; 2], [BASE; 2], 8),
            Err(FAULT_BAD_ENTRY_ADDR)
        );
        assert_eq!(
            r.validate_template_with_caps([BASE; 2], [BASE; 2], 8, caps),
            Ok(())
        );
        for i in 0..2 {
            let mut bad = r;
            for b in [S - 2, S + 1, S + 2, S + SRAM_SIZE, u64::MAX - 1] {
                bad.b[i] = b;
                assert_eq!(check(bad), Err(FAULT_BAD_ENTRY_ADDR));
            }
            bad.b[i] = BASE;
            assert_eq!(check(bad), Ok(()));
            let mut byte = bank();
            let bytes = (byte.count - 1) * byte.stride_bytes + byte.k * byte.n;
            byte.b[i] = S + SRAM_SIZE - u64::from(bytes);
            assert_eq!(check(byte), Ok(()));
            byte.b[i] += 1;
            assert_eq!(check(byte), Err(FAULT_BAD_ENTRY_ADDR));
        }
        assert_eq!(
            check(G2cfMmeCompactRun { count: 257, ..r }),
            Err(FAULT_BAD_ENTRY_ADDR)
        );
        let mut v2 = G2cfMmeExpertV2 {
            a: [BASE; 2],
            b: [BASE; 2],
            c: [BASE; 2],
            k: 128,
            n: 256,
            capacity: 8,
            flags: 0,
        };
        assert_eq!(validate_expert_v2(&v2), Ok(()));
        for operand in 0..3 {
            [&mut v2.a, &mut v2.b, &mut v2.c][operand][0] = S;
            assert_eq!(validate_expert_v2(&v2), Err(FAULT_BAD_ENTRY_ADDR));
            [&mut v2.a, &mut v2.b, &mut v2.c][operand][0] = BASE;
        }
    }

    #[test]
    fn physical_pitch_is_authoritative_for_clips_and_bank_bounds() {
        use crate::mem_map::{SRAM_BASE_ADDR, SRAM_SIZE};
        let end = SRAM_BASE_ADDR + SRAM_SIZE;
        let caps = CAP_ALL | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES;
        let r = G2cfMmeCompactRun {
            b: [end - (255 * 135 + 128); 2],
            count: 1,
            flags: COMPACT_PITCHED | COMPACT_TRANS_B | COMPACT_FP8,
            reserved: [131, 135, 261, 0],
            ..bank()
        };
        let check = |r| validate_compact_runs_with_caps(&[r], 4, caps);
        assert_eq!(check(r), Ok(()));
        assert_eq!(
            validate_compact_runs_with_caps(&[r], 4, caps & !CAP_COMPACT_PITCHES),
            Err(FAULT_BAD_BUCKET)
        );
        assert_eq!(
            validate_compact_runs_with_caps(&[r], 4, caps & !CAP_COMPACT_SRAM_B),
            Err(FAULT_BAD_ENTRY_ADDR)
        );
        assert_eq!(
            validate_compact_runs_with_caps(&[r], 4, caps & !CAP_COMPACT_BUCKETS),
            Err(FAULT_BAD_MODE)
        );
        for flags in [0, 1, 2, 3, 5, 8, 9, 12, 14, 15, 29] {
            assert_eq!(
                check(G2cfMmeCompactRun { flags, ..r }),
                Err(FAULT_BAD_BUCKET)
            );
        }
        for reserved in [
            [127, 135, 261, 0],
            [131, 127, 261, 0],
            [131, 135, 255, 0],
            [131, 135, 261, 1],
            [131, 65537, 261, 0],
        ] {
            assert_eq!(
                check(G2cfMmeCompactRun { reserved, ..r }),
                Err(FAULT_BAD_BUCKET)
            );
        }
        assert_eq!(
            check(G2cfMmeCompactRun {
                reserved: [131, 136, 261, 0],
                ..r
            }),
            Err(FAULT_BAD_ENTRY_ADDR)
        );
        assert_eq!(
            check(G2cfMmeCompactRun {
                stride_bytes: 255 * 135 + 127,
                ..r
            }),
            Err(FAULT_BAD_ENTRY_ADDR)
        );
        let a = end - (7 * 131 + 128);
        let c = end - 2 * (7 * 261 + 256);
        let template = |a, c| r.validate_template_with_caps([BASE, a], [c, BASE], 8, caps);
        assert_eq!(template(a, c), Ok(()));
        assert_eq!(template(a + 1, c), Err(FAULT_BAD_ENTRY_ADDR));
        assert_eq!(template(a, c + 2), Err(FAULT_BAD_ENTRY_ADDR));
    }

    #[test]
    fn controls_do_not_alias_or_escape_the_window() {
        let mut cfg = G2cfMmeCtrlV1 {
            flags: CTRL_FLAG_COMPACT_BUCKETS | CTRL_FLAG_WAIT_VIRT_TPC_SOB,
            table_hbm_addr_hi: G2CF_HBM_VA_PREFIX_VAL,
            table_entries: COMPACT_MAX_RUNS,
            router_hbm_off: COMPACT_MAX_RUNS * COMPACT_RUN_BYTES as u32,
            router_entries: G2CF_MME_ROUTER_MAX_ENTRIES,
            ..Default::default()
        };
        for mode in [MODE_PASSTHROUGH, MODE_INDEXED, MODE_ROUTED] {
            cfg.mode = mode;
            assert_eq!(validate_ctrl_config(&cfg), Err(FAULT_BAD_MODE));
        }
        cfg.mode = MODE_BUCKET_V2;
        assert_eq!(
            validate_ctrl_config(&cfg).unwrap().unwrap().table_bytes,
            32768
        );
        cfg.table_entries += 1;
        cfg.router_hbm_off = 0x10000;
        assert_eq!(validate_ctrl_config(&cfg), Err(FAULT_TABLE_OOB));
        cfg.table_entries = 1;
        cfg.router_entries = 1;
        for off in [0, 60, 66, G2CF_HBM_WINDOW_SIZE] {
            cfg.router_hbm_off = off;
            assert_eq!(validate_ctrl_config(&cfg), Err(FAULT_TABLE_OOB));
        }
        for off in [64, 68, G2CF_HBM_WINDOW_SIZE - 4] {
            cfg.router_hbm_off = off;
            assert!(validate_ctrl_config(&cfg).is_ok());
        }
        cfg.router_entries = 2;
        assert_eq!(validate_ctrl_config(&cfg), Err(FAULT_TABLE_OOB));
        cfg.flags = CTRL_FLAG_WAIT_VIRT_TPC_SOB;
        cfg.router_hbm_off = 68;
        assert_eq!(validate_ctrl_config(&cfg), Err(FAULT_TABLE_OOB));
    }

    #[test]
    fn exact_coverage_and_canonical_passthrough() {
        let mut runs = [
            bank(),
            G2cfMmeCompactRun::passthrough(5),
            G2cfMmeCompactRun { end: 9, ..bank() },
        ];
        assert_eq!(validate_compact_runs(&runs, 9), Ok(()));
        for slots in [0, 8, 10, G2CF_MME_ROUTER_MAX_ENTRIES + 1] {
            assert_eq!(validate_compact_runs(&runs, slots), Err(FAULT_TABLE_OOB));
        }
        assert_eq!(validate_compact_runs(&[], 9), Err(FAULT_TABLE_OOB));
        runs[1].end = 4;
        assert_eq!(validate_compact_runs(&runs, 9), Err(FAULT_TABLE_OOB));
        runs[1].end = 5;
        runs[1].count = 1;
        assert_eq!(validate_compact_runs(&runs, 9), Err(FAULT_BAD_BUCKET));
        let all: [_; COMPACT_MAX_RUNS as usize + 1] =
            core::array::from_fn(|i| G2cfMmeCompactRun::passthrough(i as u32 + 1));
        assert_eq!(
            validate_compact_runs(&all[..all.len() - 1], COMPACT_MAX_RUNS),
            Ok(())
        );
        assert_eq!(
            validate_compact_runs(&all, COMPACT_MAX_RUNS + 1),
            Err(FAULT_TABLE_OOB)
        );
    }

    #[test]
    fn validate_bank_end_on_both_cores_including_padded_strides() {
        let r = bank();
        let mut bf16 = G2cfMmeCompactRun {
            n: 128,
            flags: 0,
            fp8_bias: 0,
            ..r
        };
        for i in 0..2 {
            for mut run in [r, bf16] {
                run.b[i] = END - 0x1a000;
                assert_eq!(run.validate(CAP_ALL), Ok(()));
                run.b[i] += 2;
                assert_eq!(run.validate(CAP_ALL), Err(FAULT_BAD_ENTRY_ADDR));
                run.b[i] = BASE - 1;
                assert_eq!(run.validate(CAP_ALL), Err(FAULT_BAD_ENTRY_ADDR));
            }
            bf16.b[i] |= 1;
            assert_eq!(bf16.validate(CAP_ALL), Err(FAULT_BAD_ENTRY_ADDR));
            bf16.b[i] &= !1;
        }
        for stride in [0, 0x7ffe, 0x8001, 0x8000_0000] {
            assert_eq!(
                G2cfMmeCompactRun {
                    stride_bytes: stride,
                    ..bf16
                }
                .validate(CAP_ALL),
                Err(FAULT_BAD_ENTRY_ADDR)
            );
        }
        for (k, n, run) in [(65536, 32768, bf16), (65536, 65536, r)] {
            assert_eq!(
                G2cfMmeCompactRun {
                    k,
                    n,
                    count: 1,
                    stride_bytes: 0xffff_fffe,
                    ..run
                }
                .validate(CAP_ALL),
                Err(FAULT_BAD_ENTRY_ADDR)
            );
        }
        for invalid in [
            G2cfMmeCompactRun { max_rows: 0, ..r },
            G2cfMmeCompactRun {
                max_rows: 2049,
                ..r
            },
            G2cfMmeCompactRun { k: 0, ..r },
            G2cfMmeCompactRun { n: 65537, ..r },
            G2cfMmeCompactRun { count: 0, ..r },
            G2cfMmeCompactRun { count: 65537, ..r },
            G2cfMmeCompactRun { flags: 3, ..r },
            G2cfMmeCompactRun {
                reserved: [0, 0, 0, 1],
                ..r
            },
        ] {
            assert_eq!(invalid.validate(CAP_ALL), Err(FAULT_BAD_BUCKET));
        }
        for run in [r, bf16] {
            assert_eq!(
                G2cfMmeCompactRun {
                    fp8_bias: 0x67,
                    ..run
                }
                .validate(CAP_ALL),
                Err(FAULT_BAD_BIAS)
            );
        }
        assert_eq!(
            r.validate_template([BASE; 2], [BASE; 2], 7),
            Err(FAULT_BAD_BUCKET)
        );
        assert_eq!(
            r.validate_template([BASE; 2], [BASE, END - 2], 8),
            Err(FAULT_BAD_ENTRY_ADDR)
        );
        assert_eq!(r.validate_template([BASE; 2], [BASE; 2], 8), Ok(()));
    }

    #[test]
    fn empty_is_unambiguous_even_at_maximum_expert_id() {
        let run = G2cfMmeCompactRun {
            count: 65536,
            max_rows: 2048,
            ..bank()
        };
        assert_eq!(run.validate(CAP_ALL), Ok(()));
        let pass = G2cfMmeCompactRun::passthrough(4);
        let word = |expert_id, m_rows| G2cfMmeCompactSlot { expert_id, m_rows };
        assert_eq!(word(0, 0).validate(&run), Ok(()));
        assert_eq!(word(0, 0).validate(&pass), Ok(()));
        assert_eq!(word(0, 1).validate(&pass), Err(FAULT_BAD_BUCKET));
        assert_eq!(word(1, 0).validate(&run), Err(FAULT_BAD_BUCKET));
        assert_eq!(word(65535, 2048).validate(&run), Ok(()));
        assert_eq!(word(65535, 2049).validate(&run), Err(FAULT_BAD_BUCKET));
        assert_eq!(word(3, 8).validate(&bank()), Err(FAULT_TABLE_OOB));
    }
}
