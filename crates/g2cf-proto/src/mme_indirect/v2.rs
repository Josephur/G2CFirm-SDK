//! G2CF_MME_INDIRECT_V2 uses the V1 sequence handshake with a different HBM
//! table and slot stride. Serialize both arrays before publishing the config.
//! Validate the actual backing allocations and recipe geometry separately.
//! The ARC can check address arithmetic, but cannot inspect host allocations.

use super::*;

/// The expert table is 64-byte aligned and each entry occupies one cache line.
pub const G2CF_MME_EXPERT_SIZE_V2: usize = 64;
/// The slot array is 32-byte aligned.
pub const G2CF_MME_SLOT_SIZE_V2: usize = 32;
/// Maximum activation height.
pub const G2CF_MME_MAX_ROWS_V2: u32 = 2048;
/// Maximum K, N and number of rows in a backing allocation.
pub const G2CF_MME_MAX_DIM_V2: u32 = 65536;
/// A and B are FP8-143. With this bit clear, both are BF16. C is always BF16.
pub const EXPERT_FP8: u32 = 1;
/// Only update the exponent biases of a static dense FP8 descriptor.
pub const SLOT_DENSE_BIAS: u32 = 1;
/// Leave the static descriptor unchanged.
pub const SLOT_PASSTHROUGH: u32 = 2;

/// Per-expert row-major bases, indexed by MME engine. Strides are in elements.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct G2cfMmeExpertV2 {
    /// Input activation bases, one per engine.
    pub a: [u64; 2],
    /// Expert weight bases.
    pub b: [u64; 2],
    /// BF16 output bases.
    pub c: [u64; 2],
    /// Number of columns in A.
    pub k: u32,
    /// Number of columns in C.
    pub n: u32,
    /// Allocated rows in both A and C.
    pub capacity: u32,
    /// Zero or [`EXPERT_FP8`].
    pub flags: u32,
}

/// One activation, indexed by the firmware cursor. The all-zero value is
/// an empty bucket and requests NULL_DESC with normal completion signaling.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct G2cfMmeSlotV2 {
    pub expert_id: u32,
    pub a_row_off: u32,
    pub c_row_off: u32,
    pub m_rows: u32,
    /// Packed register value from [`fp8_143_bias`], zero for BF16.
    pub fp8_bias: u32,
    /// Zero for buckets, [`SLOT_DENSE_BIAS`] or [`SLOT_PASSTHROUGH`].
    pub flags: u32,
    /// Must be zero, even for empty buckets.
    pub reserved: [u32; 2],
}

const _: () = {
    assert!(size_of::<G2cfMmeExpertV2>() == G2CF_MME_EXPERT_SIZE_V2);
    assert!(offset_of!(G2cfMmeExpertV2, a) == 0);
    assert!(offset_of!(G2cfMmeExpertV2, b) == 16);
    assert!(offset_of!(G2cfMmeExpertV2, c) == 32);
    assert!(offset_of!(G2cfMmeExpertV2, k) == 48);
    assert!(offset_of!(G2cfMmeExpertV2, n) == 52);
    assert!(offset_of!(G2cfMmeExpertV2, capacity) == 56);
    assert!(offset_of!(G2cfMmeExpertV2, flags) == 60);

    assert!(size_of::<G2cfMmeSlotV2>() == G2CF_MME_SLOT_SIZE_V2);
    assert!(offset_of!(G2cfMmeSlotV2, expert_id) == 0);
    assert!(offset_of!(G2cfMmeSlotV2, a_row_off) == 4);
    assert!(offset_of!(G2cfMmeSlotV2, c_row_off) == 8);
    assert!(offset_of!(G2cfMmeSlotV2, m_rows) == 12);
    assert!(offset_of!(G2cfMmeSlotV2, fp8_bias) == 16);
    assert!(offset_of!(G2cfMmeSlotV2, flags) == 20);
    assert!(offset_of!(G2cfMmeSlotV2, reserved) == 24);
};

impl G2cfMmeExpertV2 {
    pub fn to_le_bytes(&self) -> [u8; G2CF_MME_EXPERT_SIZE_V2] {
        let mut bytes = [0; G2CF_MME_EXPERT_SIZE_V2];
        for (i, base) in [self.a, self.b, self.c].iter().flatten().enumerate() {
            write_u64_le(&mut bytes, i * 8, *base);
        }
        write_u32_le(&mut bytes, 48, self.k);
        write_u32_le(&mut bytes, 52, self.n);
        write_u32_le(&mut bytes, 56, self.capacity);
        write_u32_le(&mut bytes, 60, self.flags);
        bytes
    }

    pub fn from_le_bytes(src: &[u8]) -> Result<Self, ProtoError> {
        if src.len() < G2CF_MME_EXPERT_SIZE_V2 {
            return Err(ProtoError::BufferTooSmall {
                expected: G2CF_MME_EXPERT_SIZE_V2,
                actual: src.len(),
            });
        }
        let pair = |offset| [read_u64_le(src, offset), read_u64_le(src, offset + 8)];
        Ok(Self {
            a: pair(0),
            b: pair(16),
            c: pair(32),
            k: read_u32_le(src, 48),
            n: read_u32_le(src, 52),
            capacity: read_u32_le(src, 56),
            flags: read_u32_le(src, 60),
        })
    }
}

impl G2cfMmeSlotV2 {
    pub fn dense_bias(fp8_bias: u32) -> Self {
        Self {
            flags: SLOT_DENSE_BIAS,
            fp8_bias,
            ..Self::default()
        }
    }

    pub fn passthrough() -> Self {
        Self {
            flags: SLOT_PASSTHROUGH,
            ..Self::default()
        }
    }

    pub fn to_le_bytes(&self) -> [u8; G2CF_MME_SLOT_SIZE_V2] {
        let mut bytes = [0; G2CF_MME_SLOT_SIZE_V2];
        write_u32_le(&mut bytes, 0, self.expert_id);
        write_u32_le(&mut bytes, 4, self.a_row_off);
        write_u32_le(&mut bytes, 8, self.c_row_off);
        write_u32_le(&mut bytes, 12, self.m_rows);
        write_u32_le(&mut bytes, 16, self.fp8_bias);
        write_u32_le(&mut bytes, 20, self.flags);
        write_u32_le(&mut bytes, 24, self.reserved[0]);
        write_u32_le(&mut bytes, 28, self.reserved[1]);
        bytes
    }

    pub fn from_le_bytes(src: &[u8]) -> Result<Self, ProtoError> {
        if src.len() < G2CF_MME_SLOT_SIZE_V2 {
            return Err(ProtoError::BufferTooSmall {
                expected: G2CF_MME_SLOT_SIZE_V2,
                actual: src.len(),
            });
        }
        Ok(Self {
            expert_id: read_u32_le(src, 0),
            a_row_off: read_u32_le(src, 4),
            c_row_off: read_u32_le(src, 8),
            m_rows: read_u32_le(src, 12),
            fp8_bias: read_u32_le(src, 16),
            flags: read_u32_le(src, 20),
            reserved: [read_u32_le(src, 24), read_u32_le(src, 28)],
        })
    }
}

/// Pack ARCH_NON_TENSOR_END_FP8_BIAS. The five-bit output bias must be zero
/// for V2's BF16 output. This register cannot express arbitrary channel scales.
///
/// Tier B, Gaudi 2 `mme_non_tensor_descriptor_regs.h` (FP8_BIAS) and
/// [Intel Gaudi FP8 inference guide](https://docs.habana.ai/en/latest/PyTorch/Inference_on_PyTorch/Quantization/Inference_Using_FP8.html)
/// (device_for_scales).
pub const fn fp8_143_bias(a: u32, b: u32, out: u32) -> Result<u32, u32> {
    if !matches!(a, 3 | 7 | 11 | 15) || !matches!(b, 3 | 7 | 11 | 15) || out != 0 {
        return Err(FAULT_BAD_BIAS);
    }
    Ok(a | (b << 4))
}

pub(super) fn validate_bias(word: u32) -> Result<(), u32> {
    fp8_143_bias(word & 15, (word >> 4) & 15, word >> 8).map(|_| ())
}

/// Check both live control blocks in engine order before enabling V2. Callers
/// must also pin the expected image and observe an advancing heartbeat.
pub fn validate_v2_pair(cores: &[G2cfMmeCtrlV1; 2]) -> Result<(), u32> {
    for (engine, ctrl) in cores.iter().enumerate() {
        if ctrl.magic != G2CF_MME_MAGIC
            || ctrl.abi_version != G2CF_MME_ABI_VERSION
            || ctrl.state != STATE_RUN
            || ctrl.caps & CAP_V2 != CAP_V2
            || ctrl.cfg_seq != ctrl.ack_seq
        {
            return Err(FAULT_BAD_MODE);
        }
        if ctrl.fault_code != FAULT_NONE {
            return Err(ctrl.fault_code);
        }
        if ctrl.ack_status != FAULT_NONE {
            return Err(ctrl.ack_status);
        }
        if ctrl.engine_index != engine as u32
            || mme_engine_index_from_arc_num(ctrl.arc_num) != Some(engine as u32)
        {
            return Err(FAULT_BAD_ARC_NUM);
        }
    }
    Ok(())
}

// Both layouts use 64-byte records disjoint from the published slot array.
pub(super) const fn validate_bucket_window(
    ctrl: &G2cfMmeCtrlV1,
) -> Result<Option<HbmWindowConfig>, u32> {
    let win = match validate_table_window(
        ctrl.table_hbm_addr(),
        ctrl.table_entries,
        G2CF_MME_EXPERT_SIZE_V2 as u32,
    ) {
        Ok(w) => w,
        Err(code) => return Err(code),
    };
    let start = ctrl.router_hbm_off;
    let count = ctrl.router_entries;
    let stride = if ctrl.flags & CTRL_FLAG_COMPACT_BUCKETS != 0 {
        if ctrl.table_entries > COMPACT_MAX_RUNS {
            return Err(FAULT_TABLE_OOB);
        }
        COMPACT_SLOT_BYTES as u32
    } else {
        G2CF_MME_SLOT_SIZE_V2 as u32
    };
    if count == 0
        || count > G2CF_MME_ROUTER_MAX_ENTRIES
        || start & (stride - 1) != 0
        || start > G2CF_HBM_WINDOW_SIZE - count * stride
        || (start < win.table_off + win.table_bytes && start + count * stride > win.table_off)
        || (ctrl.wd_seq_end != 0 && ctrl.wd_seq_end <= ctrl.wd_seq_start)
    {
        return Err(FAULT_TABLE_OOB);
    }
    Ok(Some(win))
}

// Every addressed byte retains the user HBM prefix.
pub(super) fn span_ok(base: u64, elements: u64, element_bytes: u64) -> bool {
    operand_span_ok(base, elements, element_bytes, false)
}

// Ordinary V2 stays HBM-only. A Compact caller can separately authorize
// the device fabric aperture. Check the entire half-open range in one space.
pub(super) fn operand_span_ok(base: u64, elements: u64, element_bytes: u64, sram: bool) -> bool {
    use crate::mem_map::{SRAM_BASE_ADDR, SRAM_SIZE};
    let Some(bytes) = elements.checked_mul(element_bytes) else {
        return false;
    };
    let Some(end) = base.checked_add(bytes) else {
        return false;
    };
    (1..=u64::from(u32::MAX)).contains(&bytes)
        && base & (element_bytes - 1) == 0
        && ((is_valid_user_hbm_va(base) && is_valid_user_hbm_va(end - 1))
            || (sram && base >= SRAM_BASE_ADDR && end <= SRAM_BASE_ADDR + SRAM_SIZE))
}

/// Validate both engines, including the final byte of all three dense matrices.
/// The caller must separately verify ownership and size of each backing allocation.
pub fn validate_expert_v2(expert: &G2cfMmeExpertV2) -> Result<(), u32> {
    validate_dimensions(expert)?;
    validate_bases(expert)
}

fn validate_dimensions(expert: &G2cfMmeExpertV2) -> Result<(), u32> {
    if expert.flags & !EXPERT_FP8 != 0
        || [expert.k, expert.n, expert.capacity]
            .iter()
            .any(|x| !(1..=G2CF_MME_MAX_DIM_V2).contains(x))
    {
        return Err(FAULT_BAD_BUCKET);
    }
    Ok(())
}

fn validate_bases(expert: &G2cfMmeExpertV2) -> Result<(), u32> {
    let k = u64::from(expert.k);
    let n = u64::from(expert.n);
    let rows = u64::from(expert.capacity);
    let input_bytes = if expert.flags == EXPERT_FP8 { 1 } else { 2 };
    for i in 0..2 {
        if !span_ok(expert.a[i], rows * k, input_bytes)
            || !span_ok(expert.b[i], k * n, input_bytes)
            || !span_ok(expert.c[i], rows * n, 2)
        {
            return Err(FAULT_BAD_ENTRY_ADDR);
        }
    }
    Ok(())
}

/// Check a slot against the actual expert table and the audited static recipe
/// height. The host must also establish that the recipe's dtype, valid-element
/// counts, strides and tiling match the selected expert.
pub fn validate_slot_v2(
    slot: &G2cfMmeSlotV2,
    experts: &[G2cfMmeExpertV2],
    static_m: u32,
) -> Result<(), u32> {
    if slot.reserved != [0, 0] {
        return Err(FAULT_BAD_BUCKET);
    }
    if slot.flags != 0 {
        if slot.expert_id | slot.a_row_off | slot.c_row_off | slot.m_rows != 0 {
            return Err(FAULT_BAD_BUCKET);
        }
        return match slot.flags {
            SLOT_DENSE_BIAS => validate_bias(slot.fp8_bias),
            SLOT_PASSTHROUGH if slot.fp8_bias == 0 => Ok(()),
            _ => Err(FAULT_BAD_BUCKET),
        };
    }
    if slot.m_rows == 0 {
        return Ok(());
    }
    if experts.len() > G2CF_MME_TABLE_MAX_ENTRIES as usize {
        return Err(FAULT_TABLE_OOB);
    }
    let expert = experts
        .get(slot.expert_id as usize)
        .ok_or(FAULT_TABLE_OOB)?;
    // Preserve the firmware's refusal order when several fields are invalid.
    validate_dimensions(expert)?;
    // Both half-open row ranges fit even for untrusted offsets.
    if slot.m_rows > G2CF_MME_MAX_ROWS_V2
        || slot.m_rows > static_m
        || slot.m_rows > expert.capacity
        || slot.a_row_off > expert.capacity - slot.m_rows
        || slot.c_row_off > expert.capacity - slot.m_rows
    {
        return Err(FAULT_BAD_BUCKET);
    }
    if expert.flags == EXPERT_FP8 {
        validate_bias(slot.fp8_bias)?;
    } else if slot.fp8_bias != 0 {
        return Err(FAULT_BAD_BIAS);
    }
    validate_bases(expert)
}

/// Pack a wave of flattened route indices into shared A and C row pools.
/// `gather[packed_row]` is the original route position for gather and scatter.
/// A repeated expert appears once unless it needs multiple template tiles.
/// Each input route denotes an active pair, so omit padding before calling.
///
/// Supply one bias and one scratch cursor per expert. All experts in a wave
/// share the same A/C buffers, geometry and precision. The caller audits the
/// static descriptor and maps the actual buffers before publishing. Returns
/// the number of active slots. Remaining slots request NULL_DESC. On error
/// the slot buffer is cleared and the caller must discard the plan.
pub fn plan_buckets_v2(
    routes: &[u32],
    experts: &[G2cfMmeExpertV2],
    biases: &[u32],
    tile_rows: u32,
    cursors: &mut [u32],
    gather: &mut [u32],
    slots: &mut [G2cfMmeSlotV2],
) -> Result<usize, u32> {
    slots.fill(G2cfMmeSlotV2::default());
    let Some(first) = experts.first() else {
        return Err(FAULT_TABLE_OOB);
    };
    if experts.len() > G2CF_MME_TABLE_MAX_ENTRIES as usize
        || routes.len() > G2CF_MME_MAX_DIM_V2 as usize
        || slots.is_empty()
        || slots.len() > G2CF_MME_ROUTER_MAX_ENTRIES as usize
        || cursors.len() != experts.len()
        || biases.len() != experts.len()
        || gather.len() != routes.len()
    {
        return Err(FAULT_TABLE_OOB);
    }
    if !(1..=G2CF_MME_MAX_ROWS_V2).contains(&tile_rows) || routes.len() > first.capacity as usize {
        return Err(FAULT_BAD_BUCKET);
    }
    cursors.fill(0);
    for &id in routes {
        *cursors.get_mut(id as usize).ok_or(FAULT_TABLE_OOB)? += 1;
    }

    // Prefix sums partition all routes into disjoint bounded runs.
    let mut active = 0;
    for (id, (&count, e)) in cursors.iter().zip(experts).enumerate() {
        if count == 0 {
            continue;
        }
        if (e.a, e.c, e.k, e.n, e.flags, e.capacity)
            != (
                first.a,
                first.c,
                first.k,
                first.n,
                first.flags,
                first.capacity,
            )
        {
            return Err(FAULT_BAD_BUCKET);
        }
        validate_expert_v2(e)?;
        if e.flags == EXPERT_FP8 {
            validate_bias(biases[id])?;
        } else if biases[id] != 0 {
            return Err(FAULT_BAD_BIAS);
        }
        active += count.div_ceil(tile_rows) as usize;
    }
    if active > slots.len() {
        return Err(FAULT_TABLE_OOB);
    }
    let mut base = 0;
    let mut next = 0;
    for (id, cursor) in cursors.iter_mut().enumerate() {
        let mut left = *cursor;
        *cursor = base;
        while left != 0 {
            let rows = left.min(tile_rows);
            slots[next] = G2cfMmeSlotV2 {
                expert_id: id as u32,
                a_row_off: base,
                c_row_off: base,
                m_rows: rows,
                fp8_bias: biases[id],
                ..Default::default()
            };
            next += 1;
            base += rows;
            left -= rows;
        }
    }
    for (source, &id) in routes.iter().enumerate() {
        let cursor = &mut cursors[id as usize];
        gather[*cursor as usize] = source as u32;
        *cursor += 1;
    }
    Ok(active)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x1001_6000_1000_0000;

    fn expert() -> G2cfMmeExpertV2 {
        G2cfMmeExpertV2 {
            a: [BASE, BASE + 0x1000],
            b: [BASE + 0x2000, BASE + 0x3000],
            c: [BASE + 0x4000, BASE + 0x5000],
            k: 512,
            n: 2048,
            capacity: 4096,
            flags: 0,
        }
    }

    #[test]
    fn deduplicated_wave_tiles_only_long_runs_and_nulls_unused_slots() {
        let mut experts = [expert(); 3];
        for (id, e) in experts.iter_mut().enumerate() {
            e.flags = EXPERT_FP8;
            e.b = [BASE + 0x1000000 * (id as u64 + 1); 2];
        }
        let mut slots = [G2cfMmeSlotV2::passthrough(); 4];
        let mut gather = [0; 5];
        let routes = [2, 0, 2, 2, 0];
        assert_eq!(
            plan_buckets_v2(
                &routes,
                &experts,
                &[0xb7, 0x77, 0x37],
                2,
                &mut [0; 3],
                &mut gather,
                &mut slots
            ),
            Ok(3)
        );
        assert_eq!(gather, [1, 4, 0, 2, 3]);
        assert_eq!(
            slots.map(|s| (s.expert_id, s.a_row_off, s.m_rows, s.fp8_bias)),
            [
                (0, 0, 2, 0xb7),
                (2, 2, 2, 0x37),
                (2, 4, 1, 0x37),
                (0, 0, 0, 0)
            ]
        );
        for s in slots {
            assert_eq!(s.a_row_off, s.c_row_off);
            assert_eq!(validate_slot_v2(&s, &experts, 2), Ok(()));
        }
        for (ids, tile, fault) in [
            (routes, 1, FAULT_TABLE_OOB),
            (routes, 0, FAULT_BAD_BUCKET),
            ([0, 1, 2, 3, 0], 2, FAULT_TABLE_OOB),
        ] {
            slots.fill(G2cfMmeSlotV2::passthrough());
            assert_eq!(
                plan_buckets_v2(
                    &ids,
                    &experts,
                    &[0x77; 3],
                    tile,
                    &mut [0; 3],
                    &mut gather,
                    &mut slots
                ),
                Err(fault)
            );
            assert_eq!(slots, [G2cfMmeSlotV2::default(); 4]);
        }
    }

    #[test]
    fn v1_envelope_retains_magic_and_gates_v2_on_both_engines() {
        let core = G2cfMmeCtrlV1 {
            magic: G2CF_MME_MAGIC,
            abi_version: 1,
            caps: CAP_ALL,
            state: STATE_RUN,
            arc_num: 31,
            ..Default::default()
        };
        let mut cores = [
            core,
            G2cfMmeCtrlV1 {
                arc_num: 32,
                engine_index: 1,
                ..core
            },
        ];
        assert_eq!(validate_v2_pair(&cores), Ok(()));
        assert_eq!(G2cfMmeCtrlV1::parse_verified(&core.to_le_bytes()), Ok(core));
        cores[1].caps = 0x7f;
        assert!(G2cfMmeCtrlV1::parse_verified(&cores[1].to_le_bytes()).is_ok());
        assert_eq!(validate_v2_pair(&cores), Err(FAULT_BAD_MODE));
        cores[1].caps = CAP_ALL;
        cores[0].arc_num = 32;
        assert_eq!(validate_v2_pair(&cores), Err(FAULT_BAD_ARC_NUM));
        cores[0] = core;
        cores[0].cfg_seq = 1;
        assert_eq!(validate_v2_pair(&cores), Err(FAULT_BAD_MODE));
        cores[0].ack_seq = 1;
        cores[0].fault_code = FAULT_BAD_BUCKET;
        assert_eq!(validate_v2_pair(&cores), Err(FAULT_BAD_BUCKET));
    }

    #[test]
    fn little_endian_abi_offsets_and_truncated_reads() {
        let expert = expert();
        let bytes = expert.to_le_bytes();
        assert_eq!(read_u64_le(&bytes, 24), expert.b[1]);
        assert_eq!(read_u64_le(&bytes, 32), expert.c[0]);
        assert_eq!(read_u32_le(&bytes, 52), expert.n);
        assert_eq!(G2cfMmeExpertV2::from_le_bytes(&bytes), Ok(expert));
        assert!(G2cfMmeExpertV2::from_le_bytes(&bytes[..63]).is_err());

        let slot = G2cfMmeSlotV2 {
            expert_id: 13,
            a_row_off: 20,
            c_row_off: 7,
            m_rows: 9,
            fp8_bias: 0xb7,
            flags: 0,
            reserved: [0, 0],
        };
        let bytes = slot.to_le_bytes();
        assert_eq!(read_u32_le(&bytes, 12), 9);
        assert_eq!(read_u32_le(&bytes, 16), 0xb7);
        assert_eq!(G2cfMmeSlotV2::from_le_bytes(&bytes), Ok(slot));
        assert!(G2cfMmeSlotV2::from_le_bytes(&bytes[..31]).is_err());
    }

    #[test]
    fn slot_and_expert_arrays_fit_one_window_without_overlap() {
        let mut cfg = G2cfMmeCtrlV1 {
            mode: MODE_BUCKET_V2,
            flags: CTRL_FLAG_WAIT_VIRT_TPC_SOB,
            table_entries: 2,
            router_entries: 2,
            router_hbm_off: 192,
            ..Default::default()
        };
        cfg.set_table_hbm_addr(BASE + 64);
        assert_eq!(
            validate_ctrl_config(&cfg).unwrap().unwrap().table_bytes,
            128
        );
        for off in [0, 192, G2CF_HBM_WINDOW_SIZE - 64] {
            cfg.router_hbm_off = off;
            assert!(validate_ctrl_config(&cfg).is_ok());
        }
        for off in [32, 64, 160, 193, G2CF_HBM_WINDOW_SIZE - 32, u32::MAX - 31] {
            cfg.router_hbm_off = off;
            assert_eq!(validate_ctrl_config(&cfg), Err(FAULT_TABLE_OOB));
        }
        cfg.router_hbm_off = 0;
        for count in [0, 65537, u32::MAX] {
            cfg.router_entries = count;
            assert_eq!(validate_ctrl_config(&cfg), Err(FAULT_TABLE_OOB));
        }
        cfg.router_entries = 1;
        cfg.set_table_hbm_addr(BASE + 32);
        assert_eq!(validate_ctrl_config(&cfg), Err(FAULT_TABLE_OOB));
        cfg.set_table_hbm_addr(BASE + u64::from(G2CF_HBM_WINDOW_SIZE) - 64);
        assert_eq!(validate_ctrl_config(&cfg), Err(FAULT_TABLE_OOB));
        cfg.table_entries = 1;
        assert!(validate_ctrl_config(&cfg).is_ok());
        cfg.wd_seq_start = 5;
        cfg.wd_seq_end = 5;
        assert_eq!(validate_ctrl_config(&cfg), Err(FAULT_TABLE_OOB));
        cfg.wd_seq_end = 6;
        cfg.flags |= 1 << 5;
        assert_eq!(validate_ctrl_config(&cfg), Err(FAULT_BAD_MODE));
    }

    #[test]
    fn both_engines_check_address_spans_and_alignment() {
        let mut e = expert();
        e.a[0] |= 1;
        assert_eq!(validate_expert_v2(&e), Err(FAULT_BAD_ENTRY_ADDR));
        e.flags = EXPERT_FP8;
        e.b[1] |= 1;
        assert!(validate_expert_v2(&e).is_ok());
        e.c[1] |= 1;
        assert_eq!(validate_expert_v2(&e), Err(FAULT_BAD_ENTRY_ADDR));
        e.c[1] = 0x1001_6100_0000_0000 - u64::from(e.capacity) * u64::from(e.n) * 2;
        assert!(validate_expert_v2(&e).is_ok());
        e.c[1] += 2;
        assert_eq!(validate_expert_v2(&e), Err(FAULT_BAD_ENTRY_ADDR));
        e.b[0] = u64::MAX;
        assert_eq!(validate_expert_v2(&e), Err(FAULT_BAD_ENTRY_ADDR));

        let mut e = G2cfMmeExpertV2 {
            k: 65536,
            n: 65536,
            flags: EXPERT_FP8,
            ..expert()
        };
        assert_eq!(validate_expert_v2(&e), Err(FAULT_BAD_ENTRY_ADDR)); // B needs 2^32 bytes
        e.n = 65535;
        assert!(validate_expert_v2(&e).is_ok());
        e.flags = 0;
        assert_eq!(validate_expert_v2(&e), Err(FAULT_BAD_ENTRY_ADDR));
        e.k = 65537;
        assert_eq!(validate_expert_v2(&e), Err(FAULT_BAD_BUCKET));
        e.k = 0;
        assert_eq!(validate_expert_v2(&e), Err(FAULT_BAD_BUCKET));
    }

    #[test]
    fn check_every_height_and_both_offset_bounds() {
        let mut slot = G2cfMmeSlotV2::default();
        let e = expert();
        for rows in 1..=2048 {
            slot.m_rows = rows;
            slot.a_row_off = e.capacity - rows;
            slot.c_row_off = e.capacity - rows;
            assert_eq!(validate_slot_v2(&slot, &[e], rows), Ok(()));
            assert_eq!(
                validate_slot_v2(&slot, &[e], rows - 1),
                Err(FAULT_BAD_BUCKET)
            );
            slot.a_row_off += 1;
            assert_eq!(validate_slot_v2(&slot, &[e], rows), Err(FAULT_BAD_BUCKET));
            slot.a_row_off = 0;
            slot.c_row_off = u32::MAX;
            assert_eq!(validate_slot_v2(&slot, &[e], rows), Err(FAULT_BAD_BUCKET));
        }
        slot.c_row_off = 0;
        slot.m_rows = 2049;
        assert_eq!(validate_slot_v2(&slot, &[e], 4096), Err(FAULT_BAD_BUCKET));
        slot.m_rows = 1;
        slot.expert_id = u32::MAX;
        assert_eq!(validate_slot_v2(&slot, &[e], 1), Err(FAULT_TABLE_OOB));
        slot.m_rows = 0;
        slot.fp8_bias = u32::MAX;
        assert_eq!(validate_slot_v2(&slot, &[], 0), Ok(())); // skipped before any table read
        slot.reserved[1] = 1;
        assert_eq!(validate_slot_v2(&slot, &[], 0), Err(FAULT_BAD_BUCKET));
    }

    #[test]
    fn dense_and_expert_bias_validation() {
        let mut slot = G2cfMmeSlotV2 {
            m_rows: 1,
            ..Default::default()
        };
        let fp8 = G2cfMmeExpertV2 {
            flags: EXPERT_FP8,
            ..expert()
        };
        for a in [3, 7, 11, 15] {
            for b in [3, 7, 11, 15] {
                let bias = fp8_143_bias(a, b, 0).unwrap();
                assert_eq!(bias, a + 16 * b);
                slot.fp8_bias = bias;
                assert!(validate_slot_v2(&slot, &[fp8], 1).is_ok());
                assert_eq!(validate_slot_v2(&slot, &[expert()], 1), Err(FAULT_BAD_BIAS));
                assert!(validate_slot_v2(&G2cfMmeSlotV2::dense_bias(bias), &[], 0).is_ok());
            }
        }
        for word in [0, 0x47, 0x7a, 0x177, 0x8000_0077] {
            slot.fp8_bias = word;
            assert_eq!(validate_slot_v2(&slot, &[fp8], 1), Err(FAULT_BAD_BIAS));
            assert_eq!(
                validate_slot_v2(&G2cfMmeSlotV2::dense_bias(word), &[], 0),
                Err(FAULT_BAD_BIAS)
            );
        }
        let mut pass = G2cfMmeSlotV2::passthrough();
        assert!(validate_slot_v2(&pass, &[], 0).is_ok());
        pass.fp8_bias = 0x77;
        assert_eq!(validate_slot_v2(&pass, &[], 0), Err(FAULT_BAD_BUCKET));
        slot.flags = SLOT_DENSE_BIAS;
        slot.fp8_bias = 0x77;
        assert_eq!(validate_slot_v2(&slot, &[fp8], 1), Err(FAULT_BAD_BUCKET));
        slot.m_rows = 0;
        slot.flags |= SLOT_PASSTHROUGH;
        assert_eq!(validate_slot_v2(&slot, &[], 0), Err(FAULT_BAD_BUCKET));
    }
}
