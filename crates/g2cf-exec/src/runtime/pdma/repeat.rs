// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in Mode 1 qualification for repeated/strided PDMA rings, ordered
//! gates and early stop on the pinned `Workers::Pair` release images.
//!
//! Uses only private SM2 slots 6 (gate ticket) and 7 (completion receipt)
//! inside `g2cf_sos`, never touching slots 0..=5, SCAL CG watchdogs, or
//! DCCM queues. No stock scheduler stream points into this owner.

mod cases;
mod flight;
#[cfg(test)]
mod tests;

use super::{
    Allocation, Device, Images, MODE, PAGE, RECEIPT, Result, Role, SEQ, SLOT, Storage, Worker,
    Workers, p, stable, sync,
};
use crate::runtime::sync::Resources;

/// Exclusive SM2 private slot for the Mode 1 gate ticket SOB (`SM2 SOB 518`).
/// Slots `0..=1` belong to ROT and `2..=4` may belong to network eDMA; slot `5`
/// stays idle and slot `7` is `RECEIPT` (`SM2 SOB 519`).
const GATE_SLOT: usize = 6;
const RECEIPT_SLOT: usize = SLOT;
const GATE_SOB: u32 = sync::SM * 8192 + sync::SOB + GATE_SLOT as u32;
const RECEIPT_SOB: u32 = RECEIPT;

/// Main data+guard buffer extent (512 KiB = 128 pages). D2D cases partition
/// this into two disjoint 256 KiB halves so source and destination strided
/// envelopes never overlap.
const DATA_BYTES: u32 = 128 * PAGE;
const D2D_HALF_BYTES: u32 = DATA_BYTES / 2;

/// Extra HBM scratch pages strictly outside the data window for peer-worker
/// gate-ticket WRCOMP transfers (`gate_src` + `gate_dst`).
const HBM_GATE_GUARD_OFF: u32 = DATA_BYTES;
const HBM_GATE_DST_OFF: u32 = DATA_BYTES + PAGE;
const HBM_TOTAL_BYTES: u32 = DATA_BYTES + 2 * PAGE;

const _: () = {
    assert!(GATE_SLOT < 8 && RECEIPT_SLOT < 8 && GATE_SLOT != RECEIPT_SLOT);
    assert!(GATE_SLOT >= 4 && RECEIPT_SLOT >= 4);
    assert!(GATE_SOB < p::SOB_MAX && RECEIPT_SOB < p::SOB_MAX);
    assert!(DATA_BYTES.is_multiple_of(PAGE) && D2D_HALF_BYTES.is_multiple_of(PAGE));
    assert!(HBM_TOTAL_BYTES == DATA_BYTES + 2 * PAGE);
};

/// Pure geometry record validated before any Mode 1 publication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HostSpan {
    pub dev_addr: u64,
    pub core_addr: u32,
    pub host_addr: usize,
    pub bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LayoutCheck {
    pub host_pool_dev: u64,
    pub host_pool_core: u32,
    pub host_pool_host: usize,
    pub host_pool_size: u64,
    pub hbm_pool_dev: u64,
    pub hbm_pool_size: u64,
    pub tx_page: HostSpan,
    pub rx_page: HostSpan,
    pub gate_host: HostSpan,
    pub bounce: HostSpan,
    pub hbm_dev: u64,
    pub hbm_bytes: u64,
    pub gate_sob_addr: u64,
    pub receipt_sob_addr: u64,
    pub initial_counters: [u32; 8],
}

fn spans_overlap_u64(a: u64, a_len: u64, b: u64, b_len: u64) -> bool {
    let (Some(a_end), Some(b_end)) = (a.checked_add(a_len), b.checked_add(b_len)) else {
        return true;
    };
    a < b_end && b < a_end
}

fn spans_overlap_usize(a: usize, a_len: usize, b: usize, b_len: usize) -> bool {
    let (Some(a_end), Some(b_end)) = (a.checked_add(a_len), b.checked_add(b_len)) else {
        return true;
    };
    a < b_end && b < a_end
}

/// Validate every host, HBM, ARC-core, and SM2 SOB extent offline or live.
fn validate_layout(layout: &LayoutCheck, protected_hbm: &[(u64, u64)]) -> Result<()> {
    if layout.host_pool_host == 0 || layout.host_pool_size == 0 || layout.hbm_pool_size == 0 {
        return Err("PDMA repeat pool metadata invalid".into());
    }
    let host_items = [
        ("tx_page", layout.tx_page, u64::from(PAGE), true),
        ("rx_page", layout.rx_page, u64::from(PAGE), true),
        ("gate_host", layout.gate_host, u64::from(PAGE), false),
        ("bounce", layout.bounce, u64::from(DATA_BYTES), false),
    ];
    for (name, span, expected_bytes, need_ring_core) in host_items {
        if span.bytes != expected_bytes {
            return Err(format!("PDMA repeat {name} length mismatch").into());
        }
        let len_u32 = u32::try_from(span.bytes)?;
        let len_usize = usize::try_from(span.bytes)?;
        if span.host_addr == 0
            || !span.host_addr.is_multiple_of(4)
            || span.host_addr.checked_add(len_usize).is_none()
            || !span.dev_addr.is_multiple_of(u64::from(PAGE))
            || !p::host_span_valid(span.dev_addr, len_u32)
        {
            return Err(format!("PDMA repeat {name} host VA/device VA invalid").into());
        }
        let offset = span
            .dev_addr
            .checked_sub(layout.host_pool_dev)
            .ok_or_else(|| format!("PDMA repeat {name} below host_shared"))?;
        if span.bytes > layout.host_pool_size || offset > layout.host_pool_size - span.bytes {
            return Err(format!("PDMA repeat {name} exceeds host_shared extent").into());
        }
        let off_usize = usize::try_from(offset)?;
        if layout.host_pool_host.checked_add(off_usize) != Some(span.host_addr) {
            return Err(format!("PDMA repeat {name} host mapping mismatch").into());
        }
        if need_ring_core {
            let off_u32 = u32::try_from(offset)?;
            if span.core_addr >> 28 != 9
                || layout.host_pool_core.checked_add(off_u32) != Some(span.core_addr)
                || !p::ring_core_addr_valid(span.core_addr)
            {
                return Err(format!("PDMA repeat {name} ARC core address invalid").into());
            }
        }
    }
    for i in 0..host_items.len() {
        for j in (i + 1)..host_items.len() {
            let a = host_items[i].1;
            let b = host_items[j].1;
            if spans_overlap_u64(a.dev_addr, a.bytes, b.dev_addr, b.bytes)
                || spans_overlap_usize(a.host_addr, a.bytes as usize, b.host_addr, b.bytes as usize)
            {
                return Err(format!(
                    "PDMA repeat host buffers {} and {} overlap",
                    host_items[i].0, host_items[j].0
                )
                .into());
            }
        }
    }
    if layout.hbm_bytes != u64::from(HBM_TOTAL_BYTES)
        || !layout.hbm_dev.is_multiple_of(u64::from(PAGE))
        || !p::hbm_span_valid(layout.hbm_dev, HBM_TOTAL_BYTES)
    {
        return Err("PDMA repeat HBM allocation invalid".into());
    }
    let hbm_off = layout
        .hbm_dev
        .checked_sub(layout.hbm_pool_dev)
        .ok_or("PDMA repeat HBM below global_hbm")?;
    if layout.hbm_bytes > layout.hbm_pool_size || hbm_off > layout.hbm_pool_size - layout.hbm_bytes
    {
        return Err("PDMA repeat HBM exceeds global_hbm extent".into());
    }
    for &(prot_base, prot_size) in protected_hbm {
        if prot_size == 0
            || spans_overlap_u64(layout.hbm_dev, layout.hbm_bytes, prot_base, prot_size)
        {
            return Err("PDMA repeat HBM overlaps protected pool".into());
        }
    }
    let gate_lo = p::sob_id_to_lbw_lo(GATE_SOB).ok_or("bad gate SOB")?;
    let receipt_lo = p::sob_id_to_lbw_lo(RECEIPT_SOB).ok_or("bad receipt SOB")?;
    let want_gate = (u64::from(p::G2_LBW_HI32) << 32) | u64::from(gate_lo);
    let want_receipt = (u64::from(p::G2_LBW_HI32) << 32) | u64::from(receipt_lo);
    if layout.gate_sob_addr != want_gate || layout.receipt_sob_addr != want_receipt {
        return Err("PDMA repeat SM2 gate/receipt mapping mismatch".into());
    }
    if layout.initial_counters != [0; 8] {
        return Err(format!(
            "PDMA repeat requires idle SM2 counters, found {:?}",
            layout.initial_counters
        )
        .into());
    }
    Ok(())
}

/// Exclusive pinned host, HBM, command-page, and SM2 allocations for the
/// isolated `--repeat-sweep` owner.
struct RepeatStorage {
    data: Storage,
    rx_page: Allocation,
    gate_host: Allocation,
}

impl RepeatStorage {
    fn new(dev: &mut Device) -> Result<Self> {
        let tx_page = dev.allocate(c"host_shared", PAGE.into(), PAGE.into())?;
        let rx_page = dev.allocate(c"host_shared", PAGE.into(), PAGE.into())?;
        let gate_host = dev.allocate(c"host_shared", PAGE.into(), PAGE.into())?;
        let bounce = dev.allocate(c"host_shared", DATA_BYTES.into(), PAGE.into())?;
        let hbm = dev.allocate(c"global_hbm", HBM_TOTAL_BYTES.into(), PAGE.into())?;
        let sync = Resources::discover(dev)?;
        let (_, host_pool) = dev.pool_info(c"host_shared")?;
        let (_, hbm_pool) = dev.pool_info(c"global_hbm")?;
        let mut protected = Vec::with_capacity(2);
        for name in [c"hbm_binary", c"hbm_shared"] {
            let (_, info) = dev.pool_info(name)?;
            protected.push((info.device_base_address, info.total_size));
        }
        let span_of = |a: &Allocation| HostSpan {
            dev_addr: a.info.device_address,
            core_addr: a.info.core_address,
            host_addr: a.info.host_address as usize,
            bytes: a.bytes,
        };
        let check = LayoutCheck {
            host_pool_dev: host_pool.device_base_address,
            host_pool_core: host_pool.core_base_address,
            host_pool_host: host_pool.host_base_address as usize,
            host_pool_size: host_pool.total_size,
            hbm_pool_dev: hbm_pool.device_base_address,
            hbm_pool_size: hbm_pool.total_size,
            tx_page: span_of(&tx_page),
            rx_page: span_of(&rx_page),
            gate_host: span_of(&gate_host),
            bounce: span_of(&bounce),
            hbm_dev: hbm.info.device_address,
            hbm_bytes: hbm.bytes,
            gate_sob_addr: sync.pool.sob_address(GATE_SLOT as u32)?,
            receipt_sob_addr: sync.pool.sob_address(RECEIPT_SLOT as u32)?,
            initial_counters: sync.all_counters(),
        };
        validate_layout(&check, &protected)?;
        Ok(Self {
            data: Storage {
                page: tx_page,
                bounce,
                hbm: hbm.info.device_address,
                bytes: DATA_BYTES,
                sync,
            },
            rx_page,
            gate_host,
        })
    }

    fn page(&self, role: Role) -> &Allocation {
        match role {
            Role::Tx => &self.data.page,
            Role::Rx => &self.rx_page,
        }
    }
}

/// Run the opt-in Mode 1 repeated, strided, gated and early-cancel PDMA
/// qualification under an exclusive `Workers::Pair` lease. No scheduler
/// packets are sent and no other role's private SM2 slots are touched.
pub fn repeat_sweep() -> Result<()> {
    Device::scoped(Images::Pdma(Workers::Pair), |dev| {
        let tx = Worker::discover(dev, Role::Tx)?;
        let rx = Worker::discover(dev, Role::Rx)?;
        let storage = RepeatStorage::new(dev)?;
        let mut live = flight::LiveOwner::new(dev, tx, rx, storage)?;
        cases::run_repeat_sweep(&mut live)
    })
}
