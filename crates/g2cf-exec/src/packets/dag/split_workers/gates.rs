// SPDX-License-Identifier: MIT OR Apache-2.0
//! Find the split point and rule out later dependency waits in the static body.
use super::*;

const MME_DESC_BULK_SIZE64: u32 = 91;
const MME_DESC_BULK_CTL: u32 = (1 << 31) | (1 << 30) | (2 << 24) | (0xb008 << 8);
const MSG_LONG_EB_CTL: u32 = 0xa300_0000;
const MSG_LONG_NOWAIT_CTL: u32 = 0x8300_0000;
const RETIRE_ACK: i16 = 1 << 8;

fn check_mon_arm(
    w: &[u32],
    row_delta: u32,
    first_mon: &mut Option<u64>,
    sm_out: &mut Option<u64>,
) -> Result<(u64, u32, u32)> {
    if w.len() < 4 || w[1] != MSG_LONG_EB_CTL {
        return Err(PacketError::Job);
    }
    let arm = w[0];
    let target = arm >> 17;
    if target == 0 || arm & (1 << 16) != 0 || !(!arm & 0xff00).is_power_of_two() {
        return Err(PacketError::Sync);
    }
    let addr = u64::from(w[2]) | (u64::from(w[3]) << 32);
    let sm = addr & !0xffff;
    let word = (w[2] & 0xffff) / 4;
    if addr & 3 != 0 {
        return Err(PacketError::Sync);
    }
    let row = word.checked_sub(0xe000 / 4).ok_or(PacketError::Sync)?;
    SyncPool::new(sm, 0, 1, row, 1)?;
    if let Some(prev_sm) = *sm_out {
        if prev_sm != sm {
            return Err(PacketError::Sync);
        }
    } else {
        *sm_out = Some(sm);
    }
    if let Some(base) = *first_mon {
        if base.checked_add(4 * u64::from(row_delta)) != Some(addr) {
            return Err(PacketError::Sync);
        }
    } else {
        if row_delta != 0 {
            return Err(PacketError::Sync);
        }
        *first_mon = Some(addr);
    }
    Ok((addr, target, arm))
}

fn check_fence3(w: &[u32]) -> Result<()> {
    if w != qman_fence3() {
        return Err(PacketError::Sync);
    }
    Ok(())
}

pub(super) fn check_mme_entry_gates(cp0: &[u32], cp1: &[u32]) -> Result<usize> {
    if cp0.len() != cp1.len() || cp0.len() < 184 {
        return Err(PacketError::Length);
    }
    let mut pos = 0usize;
    let mut sm = None;
    let mut mon_base = None;

    while pos + 2 <= cp0.len() && cp0[pos + 1] != MME_DESC_BULK_CTL {
        if ((cp0[pos + 1] >> 24) & 0x1f) == 8 || ((cp1[pos + 1] >> 24) & 0x1f) == 8 {
            return Err(PacketError::Sync);
        }
        if pos + 6 > cp0.len() {
            return Err(PacketError::Job);
        }
        let mut gate_mon = mon_base;
        let (_, target0, arm0) = check_mon_arm(&cp0[pos..pos + 4], 0, &mut gate_mon, &mut sm)?;
        let (_, target1, arm1) = check_mon_arm(&cp1[pos..pos + 4], 1, &mut gate_mon, &mut sm)?;
        if mon_base.is_none() {
            mon_base = gate_mon;
        }
        if (arm0 & 0xffff) != (arm1 & 0xffff) {
            return Err(PacketError::Sync);
        }
        check_fence3(&cp0[pos + 4..pos + 6])?;
        check_fence3(&cp1[pos + 4..pos + 6])?;
        pos += 6;

        let has_adj0 = pos + 4 <= cp0.len() && cp0[pos + 1] == MSG_LONG_NOWAIT_CTL;
        let has_adj1 = pos + 4 <= cp1.len() && cp1[pos + 1] == MSG_LONG_NOWAIT_CTL;
        if has_adj0 || has_adj1 {
            if !(has_adj0 && has_adj1) {
                return Err(PacketError::Sync);
            }
            let addr0 = u64::from(cp0[pos + 2]) | (u64::from(cp0[pos + 3]) << 32);
            let addr1 = u64::from(cp1[pos + 2]) | (u64::from(cp1[pos + 3]) << 32);
            let sob_sm = addr0 & !0xffff;
            let sob_word = (cp0[pos + 2] & 0xffff) / 4;
            if addr0 != addr1 || addr0 & 3 != 0 || sm != Some(sob_sm) {
                return Err(PacketError::Sync);
            }
            SyncPool::new(sob_sm, sob_word, 1, 0, 1)?;
            let expected_group = (sob_word >> 3) & 0xff;
            let expected_mask = (0xff ^ (1 << (sob_word & 7))) << 8;
            if (arm0 & 0xff) != expected_group || (arm0 & 0xff00) != expected_mask {
                return Err(PacketError::Sync);
            }
            // Exact per-CP retirement handshake (`edma_pipeline.rs`):
            // CP1 posts +ACK before its marker. CP0 waits for the higher
            // target and subtracts that total before its own marker.
            let expected_t0 = target1
                .checked_add(RETIRE_ACK as u32)
                .ok_or(PacketError::Sync)?;
            let neg_t0 = i16::try_from(expected_t0)
                .ok()
                .and_then(|v| v.checked_neg())
                .ok_or(PacketError::Sync)?;
            let expected_cp0_val = (1u32 << 31) | u32::from(neg_t0 as u16);
            let expected_cp1_val = (1u32 << 31) | u32::from(RETIRE_ACK as u16);
            if target0 != expected_t0
                || cp0[pos] != expected_cp0_val
                || cp1[pos] != expected_cp1_val
            {
                return Err(PacketError::Sync);
            }
            pos += 4;
        } else if target0 != target1 {
            return Err(PacketError::Sync);
        }
    }

    if pos + 184 != cp0.len()
        || cp0[pos] != MME_DESC_BULK_SIZE64
        || cp0[pos + 1] != MME_DESC_BULK_CTL
        || cp1[pos] != MME_DESC_BULK_SIZE64
        || cp1[pos + 1] != MME_DESC_BULK_CTL
    {
        return Err(PacketError::Job);
    }

    Ok(pos * 4)
}

// The only fence in a TPC work body is the self-signaled prefetch
// fence. Check each packet boundary against the full-program encoder
// in tpc.rs, without interpreting tensor payloads as QMAN commands.
pub(super) fn check_tpc_entry_fence(words: &[u32]) -> Result<usize> {
    const MB: u32 = 1 << 31;
    const EB: u32 = 1 << 29;
    const SWTC: u32 = 1 << 30;
    let wreg = |addr: u32, flags: u32| flags | (1 << 24) | (addr << 8);
    let reg = |addr: u32| wreg(addr, MB);
    let cut = if words.starts_with(&qman_fence3()) {
        2
    } else {
        0
    };
    let mut w = &words[cut..];
    if w.starts_with(&[0, wreg(0xbc38, 0)]) {
        let prefix = w.get(..36).ok_or(PacketError::Length)?;
        w = &w[36..];
        if prefix[..26]
            .chunks_exact(2)
            .any(|v| v != [0, wreg(0xbc38, 0)])
            || prefix[27] != wreg(0xbda0, 0)
            || prefix[29] != wreg(0xbda4, 0)
            || !matches!(prefix[30], 16 | 32)
            || prefix[31..]
                != [
                    wreg(0xbd94, EB),
                    1,
                    reg(0xa2c8),
                    (2 << 30) | (1 << 16) | 1,
                    8 << 24,
                ]
            || w.first() != Some(&prefix[28])
            || w.get(2) != Some(&prefix[26])
        {
            return Err(PacketError::Sync);
        }
    }
    if w.get(1) != Some(&reg(0xbae8)) || w.get(3) != Some(&reg(0xbae4)) {
        return Err(PacketError::Job);
    }
    w = &w[4..];
    for i in 0..16 {
        let base = 0xb5dc + 0x50 * i;
        if i != 0 && w.get(1) == Some(&reg(0xbadc)) {
            break;
        }
        let t = w.get(..26).ok_or(PacketError::Length)?;
        if t[1] != reg(base + 4)
            || t[3] != reg(base)
            || t[4..8] != [0, reg(base + 8), 8, MB | (2 << 24) | ((base + 12) << 8)]
            || t[24..] != [1 << 16, reg(base + 0x4c)]
        {
            return Err(PacketError::Job);
        }
        w = &w[26..];
    }
    let config = *w.get(2).ok_or(PacketError::Length)?;
    let scalars = (config >> 2) & 63;
    if scalars > 32
        || config & !0xfd != 0x0106_2002
        || w.len() != 8 + 2 * scalars.max(1) as usize
        || w[..2] != [0x8000_0001, reg(0xbadc)]
        || w[3..6] != [reg(0xbb14), 0, reg(0xbb18)]
        || w[6..w.len() - 2]
            .chunks_exact(2)
            .enumerate()
            .any(|(i, a)| a[1] != reg(0xbb20 + 4 * i as u32))
        || w[w.len() - 2..] != [0, reg(0xbba0) | SWTC]
    {
        return Err(PacketError::Job);
    }
    Ok(cut * 4)
}
