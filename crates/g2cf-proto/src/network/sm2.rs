// SPDX-License-Identifier: MIT OR Apache-2.0
//! Frozen Gaudi 2 Sync Manager 2 (`DCORE2_SYNC_MNGR_OBJS`) network pool layout
//! and `MON_STATUS` predicates shared across firmware, SDK, and external callers.
//!
//! Provenance (Tier B Habana Labs 1.24.2-481 & Tier A HL-225):
//! - `drivers/accel/habanalabs/gaudi2/gaudi2P.h:264-296`: kernel reserves SM0 only.
//! - `drivers/accel/habanalabs/gaudi2/gaudi2_security.c:2746-2753`: SM2 is 100%
//!   PB-unsecured (`HL_REGS_ALL_NON_PROT_MASK`) and mapped to userspace by SCAL.
//! - Stock SCAL 1.24.2 `gaudi2/default.json` (whole-array guarded in
//!   `crates/g2cf-exec/src/firmware/json.rs`): SM2 `sos_pools` covers `0..=333`
//!   (334 SOBs) and `monitors_pools` covers `0..=617` (618 monitors).
//! - Compute pools (`g2cf_sos` `512..=519`, `g2cf_monitors` `640..=663`) and
//!   legacy standalone `nic-wtd.json` (`g2cf_sos` `512..=527`, `g2cf_monitors`
//!   `640..=663`) leave SM2 SOBs `768..=831` and monitors `768..=815` unused.
//! - The numbers below are frozen so
//!   external software can reserve the exact same ranges.

use super::MAX_PORTS;
use crate::ProtoError;

/// Sync Manager 2 index (`DCORE2_SYNC_MNGR_OBJS`).
pub const SM2_INDEX: u32 = 2;
/// 32-bit LBW base of `DCORE2_SYNC_MNGR_OBJS`.
pub const SM2_BASE_LBW: u32 = 0xfc50_0000;
/// 64-bit LBW base of `DCORE2_SYNC_MNGR_OBJS`.
pub const SM2_BASE_64: u64 = 0x1000_007f_fc50_0000;
/// 32-bit LBW base of `DCORE2_SYNC_MNGR_OBJS.MON_ARM[0]`.
pub const SM2_MON_ARM_BASE_LBW: u32 = SM2_BASE_LBW + 0xe000;
/// 64-bit LBW base of `DCORE2_SYNC_MNGR_OBJS.MON_ARM[0]`.
pub const SM2_MON_ARM_BASE_64: u64 = SM2_BASE_64 + 0xe000;

/// Stock SCAL 1.24.2 `gaudi2/default.json` SM2 reservations (`0..334`, `0..618`).
pub const STOCK_SM2_SOB_END: u32 = 334;
pub const STOCK_SM2_MON_END: u32 = 618;

/// Unchanged compute DAG SM2 pools (`g2cf_sos` `512..=519`, `g2cf_monitors` `640..=663`).
pub const COMPUTE_SOB_POOL_NAME: &str = "g2cf_sos";
pub const COMPUTE_SOB_BASE: u32 = 512;
pub const COMPUTE_SOB_COUNT: u32 = 8;
pub const COMPUTE_MON_POOL_NAME: &str = "g2cf_monitors";
pub const COMPUTE_MON_BASE: u32 = 640;
pub const COMPUTE_MON_COUNT: u32 = 24;

/// Legacy standalone `nic-wtd.json` SM2 pool sizes (`512..=527`, `640..=663`).
pub const LEGACY_WTD_SOB_BASE: u32 = 512;
pub const LEGACY_WTD_SOB_COUNT: u32 = 16;
pub const LEGACY_WTD_MON_BASE: u32 = 640;
pub const LEGACY_WTD_MON_COUNT: u32 = 24;

/// External single-card caller SM2 SOBs (`4000..=4001`, single-card network eDMA copy path).
/// Kept strictly disjoint from every pool owned by this crate.
pub const EXTERNAL_SINGLE_CARD_SOBS: [u32; 2] = [4000, 4001];

/// Frozen multi-card network SM2 SOB pool: `g2cf_net_sos` (`768..=831`, 64 SOBs).
/// Every index is `< 2048` so `MON_CONFIG.MSB_SID == 0`, matching `g2cf_sos`.
pub const NET_SOB_POOL_NAME: &str = "g2cf_net_sos";
pub const NET_SOB_BASE: u32 = 768;
pub const NET_SOB_COUNT: u32 = 64;

/// Frozen sub-ranges inside `g2cf_net_sos` (offsets relative to [`NET_SOB_BASE`]).
pub const NET_LOCAL_ACK_OFFSET: u32 = 0;
pub const NET_LOCAL_ACK_COUNT: u32 = 24; // 768..=791: per-port local ACK (768 + hw_port)
pub const NET_TRIG_OFFSET: u32 = 24;
pub const NET_TRIG_LANES: u32 = 3;
pub const NET_TRIG_BANKS: u32 = 3;
pub const NET_TRIG_COUNT: u32 = NET_TRIG_LANES * NET_TRIG_BANKS; // 792..=800: trig[lane][bank]
pub const NET_ARR_OFFSET: u32 = 33;
pub const NET_ARR_BANKS: u32 = 2; // 801..=802: arr[0..2]
pub const NET_AUX_TRIG_OFFSET: u32 = 35;
pub const NET_AUX_TRIG_COUNT: u32 = 9; // 803..=811: aux_trig[3][3]
pub const NET_AUX_ARR_OFFSET: u32 = 44;
pub const NET_AUX_ARR_BANKS: u32 = 2; // 812..=813: aux_arr[0..2]
pub const NET_EPOCH_SYNC_OFFSET: u32 = 46;
pub const NET_EPOCH_SYNC_COUNT: u32 = 2; // 814..=815: epoch_sync[0..2]
pub const NET_DIAG_PROBE_OFFSET: u32 = 48; // 816: bind-time WTD_PROBE receipt
pub const NET_ABORT_SOB_OFFSET: u32 = 49; // 817: teardown/abort scratch
pub const NET_RESERVED_SOB_OFFSET: u32 = 50;
pub const NET_RESERVED_SOB_COUNT: u32 = 14; // 818..=831: reserved zero

/// Frozen multi-card network SM2 monitor pool: `g2cf_net_monitors` (`768..=815`, 48 monitors).
pub const NET_MON_POOL_NAME: &str = "g2cf_net_monitors";
pub const NET_MON_BASE: u32 = 768;
pub const NET_MON_COUNT: u32 = 48;

/// Frozen sub-ranges inside `g2cf_net_monitors` (offsets relative to [`NET_MON_BASE`]).
pub const NET_PORT_MON_OFFSET: u32 = 0;
pub const NET_PORT_MON_COUNT: u32 = 24; // 768..=791: per-port NIC trigger monitor (768 + hw_port)
pub const NET_AUX_MON_OFFSET: u32 = 24;
pub const NET_AUX_MON_COUNT: u32 = 24; // 792..=815: auxiliary / fallback-drain / future-waiter

/// `MON_STATUS` idle readback for a host-armed monitor after firing or disarm (Tier A HL-225).
pub const MON_STATUS_IDLE_HOST: u32 = 0x0;
/// `MON_STATUS.PROT` (bit 9): documented reset value (Tier B `sob_objs_regs.h:209`),
/// disarm write value (`gaudi2.c:11532`), and post-fire idle readback for a monitor
/// armed by an on-card QMAN (Tier A HL-225, `Q1` runs).
pub const MON_STATUS_PROT: u32 = 1 << 9;
/// `VALID` (bit 0) + `PENDING` (bits 8:1) active bits in `MON_STATUS`.
pub const MON_STATUS_ACTIVE_MASK: u32 = 0x1ff;

// ---------- Gaudi 2 Short SOB Value Encoding & Hardware Arithmetic ----------

/// Maximum stored value of a Gaudi 2 15-bit short Sync Object (`0..=32_767`).
/// Exceeding `32_767` or dropping below `0` raises `SM2_AXI_ERROR_RESPONSE`
/// ("calculated SO value overflow/underflow", Tier B `gaudi2.c:1317`, Tier A HL-225)
/// and triggers a driver hard reset (~41 s).
pub const SOB_MAX_VAL: u32 = 0x7fff;
/// `SOB_OBJ.INC` (bit 31): `0` = absolute set (`0..=32_767`), `1` = signed 16-bit add.
/// Tier B `dcore0_sync_mngr_objs_masks.h:24-31`, SCAL `SobG2::buildVal`.
pub const SOB_INC_BIT: u32 = 1 << 31;

/// Encode an absolute short SOB write (`INC = 0`, `value ∈ 0..=32_767`).
pub const fn sob_set(value: u16) -> Result<u32, ProtoError> {
    if (value as u32) > SOB_MAX_VAL {
        return Err(ProtoError::OutOfRange);
    }
    Ok(value as u32)
}

/// Encode a signed short SOB add (`INC = 1`, signed 16-bit two's-complement
/// `delta ∈ -32_767..=32_767`, `delta != 0`, matching `SyncPool::adjust_after_wait`
/// and Tier B SCAL `SobG2::buildVal`).
pub const fn sob_add(delta: i16) -> Result<u32, ProtoError> {
    if delta == 0 || delta == i16::MIN {
        return Err(ProtoError::OutOfRange);
    }
    Ok(SOB_INC_BIT | (delta as u16 as u32))
}

/// Encode a short SOB subtraction (`-amount`, `amount ∈ 1..=32_767`).
/// Note: `-1` encodes as `0x8000_ffff` (signed 16-bit `-1`), NEVER `0x8000_7fff`
/// (which adds `+32,767`, overflows the SOB, and hard-resets the card).
pub const fn sob_sub(amount: u16) -> Result<u32, ProtoError> {
    if amount == 0 || (amount as u32) > SOB_MAX_VAL {
        return Err(ProtoError::OutOfRange);
    }
    Ok(SOB_INC_BIT | ((-(amount as i16)) as u16 as u32))
}

/// Canonical short SOB `+1` add word (`0x8000_0001`).
pub const SOB_ADD_ONE: u32 = match sob_add(1) {
    Ok(w) => w,
    Err(_) => unreachable!(),
};

/// Canonical short SOB `-1` subtract word (`0x8000_ffff`, signed 16-bit `-1`).
pub const SOB_SUB_ONE: u32 = match sob_sub(1) {
    Ok(w) => w,
    Err(_) => unreachable!(),
};

/// Hardware error raised by Gaudi 2 Sync Manager on an invalid, overflowing, or
/// underflowing short SOB write (`SM2_AXI_ERROR_RESPONSE` -> hard card reset).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SobHwError {
    /// Reserved / `LONG_SOB` / out-of-range set bits written to a short SOB.
    InvalidWriteWord(u32),
    /// `current + delta > 32_767` -> `SM2_AXI_ERROR_RESPONSE` hard card reset.
    Overflow {
        current: u16,
        delta: i16,
        result: i32,
    },
    /// `current + delta < 0` -> `SM2_AXI_ERROR_RESPONSE` hard card reset.
    Underflow {
        current: u16,
        delta: i16,
        result: i32,
    },
}

impl core::fmt::Display for SobHwError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::InvalidWriteWord(w) => write!(f, "invalid SOB write word {w:#010x}"),
            Self::Overflow {
                current,
                delta,
                result,
            } => write!(
                f,
                "SOB overflow ({current} + {delta} = {result} > {SOB_MAX_VAL})"
            ),
            Self::Underflow {
                current,
                delta,
                result,
            } => write!(f, "SOB underflow ({current} + {delta} = {result} < 0)"),
        }
    }
}

/// Exact Gaudi 2 short SOB hardware write semantics (15-bit unsigned storage,
/// signed 16-bit two's-complement add, fail on overflow `> 32_767` or underflow `< 0`).
pub const fn sob_apply_write(current: u16, raw_word: u32) -> Result<u16, SobHwError> {
    if (current as u32) > SOB_MAX_VAL {
        return Err(SobHwError::InvalidWriteWord(current as u32));
    }
    if (raw_word & SOB_INC_BIT) == 0 {
        if raw_word > SOB_MAX_VAL {
            return Err(SobHwError::InvalidWriteWord(raw_word));
        }
        return Ok(raw_word as u16);
    }
    if (raw_word & 0x7fff_0000) != 0 {
        return Err(SobHwError::InvalidWriteWord(raw_word));
    }
    let delta = (raw_word & 0xffff) as u16 as i16;
    let next = (current as i32) + (delta as i32);
    if next < 0 {
        return Err(SobHwError::Underflow {
            current,
            delta,
            result: next,
        });
    }
    if next > (SOB_MAX_VAL as i32) {
        return Err(SobHwError::Overflow {
            current,
            delta,
            result: next,
        });
    }
    Ok(next as u16)
}

// Compile-time proofs that every sub-range packs cleanly and stays strictly
// disjoint from stock SCAL, compute DAG, and legacy standalone WTD pools.
const _: () = {
    assert!(NET_LOCAL_ACK_COUNT as usize == MAX_PORTS);
    assert!(NET_PORT_MON_COUNT as usize == MAX_PORTS);
    assert!(NET_LOCAL_ACK_OFFSET + NET_LOCAL_ACK_COUNT == NET_TRIG_OFFSET);
    assert!(NET_TRIG_OFFSET + NET_TRIG_COUNT == NET_ARR_OFFSET);
    assert!(NET_ARR_OFFSET + NET_ARR_BANKS == NET_AUX_TRIG_OFFSET);
    assert!(NET_AUX_TRIG_OFFSET + NET_AUX_TRIG_COUNT == NET_AUX_ARR_OFFSET);
    assert!(NET_AUX_ARR_OFFSET + NET_AUX_ARR_BANKS == NET_EPOCH_SYNC_OFFSET);
    assert!(NET_EPOCH_SYNC_OFFSET + NET_EPOCH_SYNC_COUNT == NET_DIAG_PROBE_OFFSET);
    assert!(NET_DIAG_PROBE_OFFSET + 1 == NET_ABORT_SOB_OFFSET);
    assert!(NET_ABORT_SOB_OFFSET + 1 == NET_RESERVED_SOB_OFFSET);
    assert!(NET_RESERVED_SOB_OFFSET + NET_RESERVED_SOB_COUNT == NET_SOB_COUNT);
    assert!(NET_PORT_MON_OFFSET + NET_PORT_MON_COUNT == NET_AUX_MON_OFFSET);
    assert!(NET_AUX_MON_OFFSET + NET_AUX_MON_COUNT == NET_MON_COUNT);

    // Strictly disjoint from stock SCAL SM2 pools.
    assert!(COMPUTE_SOB_BASE >= STOCK_SM2_SOB_END);
    assert!(COMPUTE_MON_BASE >= STOCK_SM2_MON_END);
    assert!(NET_SOB_BASE >= STOCK_SM2_SOB_END);
    assert!(NET_MON_BASE >= STOCK_SM2_MON_END);

    // Strictly disjoint from compute DAG pools and legacy nic-wtd.json pools.
    assert!(NET_SOB_BASE >= COMPUTE_SOB_BASE + COMPUTE_SOB_COUNT);
    assert!(NET_SOB_BASE >= LEGACY_WTD_SOB_BASE + LEGACY_WTD_SOB_COUNT);
    assert!(NET_MON_BASE >= COMPUTE_MON_BASE + COMPUTE_MON_COUNT);
    assert!(NET_MON_BASE >= LEGACY_WTD_MON_BASE + LEGACY_WTD_MON_COUNT);

    // All network SOBs share MSB_SID == 0 (< 2048) with compute SOBs; monitors fit < 2048.
    assert!(NET_SOB_BASE + NET_SOB_COUNT <= 2048);
    assert!(NET_MON_BASE + NET_MON_COUNT <= 2048);

    // Strictly disjoint from external single-card SM2 SOBs 4000 and 4001.
    let mut i = 0;
    while i < EXTERNAL_SINGLE_CARD_SOBS.len() {
        let ext = EXTERNAL_SINGLE_CARD_SOBS[i];
        assert!(ext >= STOCK_SM2_SOB_END);
        assert!(ext < COMPUTE_SOB_BASE || ext >= COMPUTE_SOB_BASE + COMPUTE_SOB_COUNT);
        assert!(ext < LEGACY_WTD_SOB_BASE || ext >= LEGACY_WTD_SOB_BASE + LEGACY_WTD_SOB_COUNT);
        assert!(ext < NET_SOB_BASE || ext >= NET_SOB_BASE + NET_SOB_COUNT);
        i += 1;
    }
};

/// Absolute SM2 SOB ID for `local_ack_sob[hw_port]` (`768 + hw_port`).
pub const fn net_local_ack_sob(hw_port: u8) -> Result<u32, ProtoError> {
    if (hw_port as usize) >= MAX_PORTS {
        return Err(ProtoError::OutOfRange);
    }
    Ok(NET_SOB_BASE + NET_LOCAL_ACK_OFFSET + hw_port as u32)
}

/// Absolute SM2 SOB ID for per-lane trigger `trig[lane][bank]` (`792 + lane * 3 + bank`).
pub const fn net_trig_sob(lane: u8, bank: u8) -> Result<u32, ProtoError> {
    if (lane as u32) >= NET_TRIG_LANES || (bank as u32) >= NET_TRIG_BANKS {
        return Err(ProtoError::OutOfRange);
    }
    Ok(NET_SOB_BASE + NET_TRIG_OFFSET + (lane as u32) * NET_TRIG_BANKS + (bank as u32))
}

/// Absolute SM2 SOB ID for alternating arrival bank `arr[bank]` (`801 + bank`).
pub const fn net_arr_sob(bank: u8) -> Result<u32, ProtoError> {
    if (bank as u32) >= NET_ARR_BANKS {
        return Err(ProtoError::OutOfRange);
    }
    Ok(NET_SOB_BASE + NET_ARR_OFFSET + bank as u32)
}

/// Absolute SM2 SOB ID for bind-time `WTD_PROBE` receipt (`816`).
pub const fn net_diag_probe_sob() -> u32 {
    NET_SOB_BASE + NET_DIAG_PROBE_OFFSET
}

/// Absolute SM2 SOB ID for teardown/abort scratch (`817`).
pub const fn net_abort_sob() -> u32 {
    NET_SOB_BASE + NET_ABORT_SOB_OFFSET
}

/// Absolute SM2 monitor row for NIC port `hw_port` (`768 + hw_port`).
pub const fn net_port_mon(hw_port: u8) -> Result<u32, ProtoError> {
    if (hw_port as usize) >= MAX_PORTS {
        return Err(ProtoError::OutOfRange);
    }
    Ok(NET_MON_BASE + NET_PORT_MON_OFFSET + hw_port as u32)
}

/// Absolute SM2 monitor row for auxiliary monitor `idx` (`792 + idx`, `idx < 24`).
pub const fn net_aux_mon(idx: u32) -> Result<u32, ProtoError> {
    if idx >= NET_AUX_MON_COUNT {
        return Err(ProtoError::OutOfRange);
    }
    Ok(NET_MON_BASE + NET_AUX_MON_OFFSET + idx)
}

/// 32-bit LBW address of SM2 SOB `sob_id` (`0..8192`).
pub const fn sm2_sob_lbw(sob_id: u32) -> Result<u32, ProtoError> {
    if sob_id >= 8192 {
        return Err(ProtoError::OutOfRange);
    }
    Ok(SM2_BASE_LBW + 4 * sob_id)
}

/// 64-bit LBW address of SM2 SOB `sob_id` (`0..8192`).
pub const fn sm2_sob_lbw64(sob_id: u32) -> Result<u64, ProtoError> {
    match sm2_sob_lbw(sob_id) {
        Ok(lo) => Ok(0x1000_007f_0000_0000 | (lo as u64)),
        Err(e) => Err(e),
    }
}

/// 32-bit LBW address of SM2 `MON_ARM[row]` (`0..2048`).
pub const fn sm2_mon_arm_lbw(row: u32) -> Result<u32, ProtoError> {
    if row >= 2048 {
        return Err(ProtoError::OutOfRange);
    }
    Ok(SM2_MON_ARM_BASE_LBW + 4 * row)
}

/// 64-bit LBW address of SM2 `MON_ARM[row]` (`0..2048`).
pub const fn sm2_mon_arm_lbw64(row: u32) -> Result<u64, ProtoError> {
    match sm2_mon_arm_lbw(row) {
        Ok(lo) => Ok(0x1000_007f_0000_0000 | (lo as u64)),
        Err(e) => Err(e),
    }
}

/// Exact `MON_STATUS` value for a **host-armed** single-SOB monitor watching
/// `sob_id` while that SOB is below `target` (e.g. `0x1fd` for `sob_id % 8 == 0`).
pub const fn expected_armed_mon_status_host(sob_id: u32) -> u32 {
    let mask = 0xff ^ (1u32 << (sob_id & 7));
    1u32 | (mask << 1)
}

/// Exact `MON_STATUS` value for an **on-card queue-armed** single-SOB monitor
/// watching `sob_id` (`PROT` bit 9 set, e.g. `0x3fd` for `sob_id % 8 == 0`, Tier A HL-225).
pub const fn expected_armed_mon_status_queue(sob_id: u32) -> u32 {
    expected_armed_mon_status_host(sob_id) | MON_STATUS_PROT
}

/// Strict idle `MON_STATUS` check: accepts **exactly** `0x0` (host-armed after
/// fire/disarm) and `0x200` (`PROT` only — reset value and post-fire state of a
/// queue-armed monitor, Tier A HL-225). Refuses every other bit.
pub const fn is_mon_status_idle(st: u32) -> bool {
    st == MON_STATUS_IDLE_HOST || st == MON_STATUS_PROT
}

/// Strict armed `MON_STATUS` check for a single-SOB monitor watching `sob_id`:
/// accepts **exactly** the host-armed form (`0x1fd` for `sob_id % 8 == 0`) and
/// the on-card queue-armed form (`0x3fd` with `PROT` bit 9 set), and refuses
/// every other value (`PRIV`, reserved bits, wrong `PENDING`, or `VALID == 0`).
pub const fn is_mon_status_armed_for_id(st: u32, sob_id: u32) -> bool {
    st == expected_armed_mon_status_host(sob_id) || st == expected_armed_mon_status_queue(sob_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_net_pool_indices_and_lbw_addresses() {
        assert_eq!(net_local_ack_sob(0).unwrap(), 768);
        assert_eq!(net_local_ack_sob(23).unwrap(), 791);
        assert!(net_local_ack_sob(24).is_err());

        assert_eq!(net_trig_sob(0, 0).unwrap(), 792);
        assert_eq!(net_trig_sob(0, 2).unwrap(), 794);
        assert_eq!(net_trig_sob(1, 0).unwrap(), 795);
        assert_eq!(net_trig_sob(2, 2).unwrap(), 800);
        assert!(net_trig_sob(3, 0).is_err());
        assert!(net_trig_sob(0, 3).is_err());

        assert_eq!(net_arr_sob(0).unwrap(), 801);
        assert_eq!(net_arr_sob(1).unwrap(), 802);
        assert!(net_arr_sob(2).is_err());

        assert_eq!(net_diag_probe_sob(), 816);
        assert_eq!(net_abort_sob(), 817);

        assert_eq!(net_port_mon(0).unwrap(), 768);
        assert_eq!(net_port_mon(23).unwrap(), 791);
        assert!(net_port_mon(24).is_err());
        assert_eq!(net_aux_mon(0).unwrap(), 792);
        assert_eq!(net_aux_mon(23).unwrap(), 815);
        assert!(net_aux_mon(24).is_err());

        assert_eq!(sm2_sob_lbw(768).unwrap(), 0xfc50_0c00);
        assert_eq!(sm2_sob_lbw64(801).unwrap(), 0x1000_007f_fc50_0c84);
        assert_eq!(sm2_mon_arm_lbw(768).unwrap(), 0xfc50_ec00);
        assert_eq!(sm2_mon_arm_lbw64(815).unwrap(), 0x1000_007f_fc50_ecbc);
        assert!(sm2_sob_lbw(8192).is_err());
        assert!(sm2_mon_arm_lbw(2048).is_err());
    }

    #[test]
    fn mon_status_accepts_only_host_and_queue_forms() {
        // Idle accepts exactly 0x0 and 0x200, nothing else.
        assert!(is_mon_status_idle(0x0));
        assert!(is_mon_status_idle(0x200));
        for bit in 0..32u32 {
            let v = 1u32 << bit;
            assert_eq!(is_mon_status_idle(v), bit == 9, "bit {bit} value {v:#x}");
            if bit != 9 {
                assert!(!is_mon_status_idle(0x200 | v), "0x200 | bit {bit}");
            }
        }

        // Armed accepts exactly host form (e.g. 0x1fd) and queue form (0x3fd), nothing else.
        assert_eq!(expected_armed_mon_status_host(512), 0x1fd);
        assert_eq!(expected_armed_mon_status_queue(512), 0x3fd);
        assert_eq!(expected_armed_mon_status_host(792), 0x1fd);
        assert_eq!(expected_armed_mon_status_queue(792), 0x3fd);
        assert_eq!(expected_armed_mon_status_host(801), 0x1fb);
        assert_eq!(expected_armed_mon_status_queue(801), 0x3fb);

        for sob_id in [512u32, 513, 768, 792, 793, 801, 802] {
            let host = expected_armed_mon_status_host(sob_id);
            let queue = expected_armed_mon_status_queue(sob_id);
            assert!(is_mon_status_armed_for_id(host, sob_id));
            assert!(is_mon_status_armed_for_id(queue, sob_id));
            assert!(!is_mon_status_armed_for_id(0x0, sob_id));
            assert!(!is_mon_status_armed_for_id(0x200, sob_id));
            for bit in 0..32u32 {
                if bit == 9 {
                    continue;
                }
                assert!(
                    !is_mon_status_armed_for_id(host ^ (1u32 << bit), sob_id),
                    "sob {sob_id} host bit {bit}"
                );
                assert!(
                    !is_mon_status_armed_for_id(queue ^ (1u32 << bit), sob_id),
                    "sob {sob_id} queue bit {bit}"
                );
            }
        }
    }

    #[test]
    fn sob_codec_and_hardware_model_catch_overflow_underflow_and_0x8000_7fff() {
        assert_eq!(SOB_ADD_ONE, 0x8000_0001);
        assert_eq!(SOB_SUB_ONE, 0x8000_ffff);
        assert_eq!(sob_set(0).unwrap(), 0);
        assert_eq!(sob_set(32_767).unwrap(), 0x7fff);
        assert!(sob_set(32_768).is_err());

        assert_eq!(sob_add(1).unwrap(), 0x8000_0001);
        assert_eq!(sob_add(-1).unwrap(), 0x8000_ffff);
        assert_eq!(sob_add(32_767).unwrap(), 0x8000_7fff);
        assert_eq!(sob_add(-32_767).unwrap(), 0x8000_8001);
        assert!(sob_add(0).is_err());
        assert!(sob_add(i16::MIN).is_err());

        assert_eq!(sob_sub(1).unwrap(), 0x8000_ffff);
        assert_eq!(sob_sub(21).unwrap(), 0x8000_ffeb);
        assert_eq!(sob_sub(32_767).unwrap(), 0x8000_8001);
        assert!(sob_sub(0).is_err());
        assert!(sob_sub(32_768).is_err());

        // Normal add/sub lifecycle stays strictly in 0..=32_767.
        let v = sob_apply_write(0, SOB_ADD_ONE).unwrap();
        assert_eq!(v, 1);
        let v = sob_apply_write(v, SOB_SUB_ONE).unwrap();
        assert_eq!(v, 0);
        assert_eq!(sob_apply_write(32_766, SOB_ADD_ONE).unwrap(), 32_767);
        assert_eq!(sob_apply_write(32_767, sob_sub(32_767).unwrap()).unwrap(), 0);

        // Regression test for HL-225 Run 2 hard reset: 0x8000_7fff adds +32,767, NOT -1!
        assert_eq!(
            sob_apply_write(1, 0x8000_7fff),
            Err(SobHwError::Overflow {
                current: 1,
                delta: 32_767,
                result: 32_768,
            })
        );
        // Overflow at 32,767 + 1 -> hard reset.
        assert_eq!(
            sob_apply_write(32_767, SOB_ADD_ONE),
            Err(SobHwError::Overflow {
                current: 32_767,
                delta: 1,
                result: 32_768,
            })
        );
        // Underflow at 0 - 1 -> hard reset.
        assert_eq!(
            sob_apply_write(0, SOB_SUB_ONE),
            Err(SobHwError::Underflow {
                current: 0,
                delta: -1,
                result: -1,
            })
        );
        // Reserved/upper bits rejected.
        assert_eq!(
            sob_apply_write(0, 0x8001_0001),
            Err(SobHwError::InvalidWriteWord(0x8001_0001))
        );
        assert_eq!(
            sob_apply_write(0, 0x0000_8000),
            Err(SobHwError::InvalidWriteWord(0x0000_8000))
        );
    }
}
