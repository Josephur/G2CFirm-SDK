// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exclusive short SOB and monitor pools for testing the static QMAN path.
use super::*;
use crate::packets::{self, Group, Job, SyncPool};
use crate::scal::{SmInfo, SoPoolInfo};

pub(super) const SM: u32 = 2;
pub(super) const SOB: u32 = 512;
pub(super) const MON: u32 = 640;
const BASE: u64 = 0x1000_007f_fc50_0000;
/// [Resources::selected_counters] mask that reads every private SOB.
pub(super) const ALL_SOBS: u8 = u8::MAX;

impl Device {
    // Read-only verification. These two SM3 pools belong exclusively to
    // the stock compute scheduler. They are separate from our SM2 counters
    // and from the completion group's rolling credit window.
    pub(super) fn check_chain_pools(&self) -> Result<()> {
        let api = &self.api;
        let sob = self.find(c"compute_sos_set_sos", api.scal_get_so_pool_handle_by_name)?;
        let mon = self.find(
            c"compute_sos_set_monitors",
            api.scal_get_so_monitor_handle_by_name,
        )?;
        let mut s = SoPoolInfo::default();
        let mut m = SoPoolInfo::default();
        // SAFETY: Both named handles belong to this live SCAL instance.
        // The two LP64 pool information records have identical layouts.
        unsafe {
            check("compute SO sets", (api.scal_so_pool_get_info)(sob, &mut s))?;
            check(
                "SO set reset monitors",
                (api.scal_monitor_pool_get_info)(mon, &mut m),
            )?;
        }
        if s.scal != self.scal || m.scal != self.scal || !chain_pools_match(&s, &m) {
            return Err("unexpected compute SO set allocation".into());
        }
        Ok(())
    }
}

fn chain_pools_match(s: &SoPoolInfo, m: &SoPoolInfo) -> bool {
    // Tier B gaudi2_arc_host_packets.h and SCAL gaudi2/default.json:
    // 128 SOBs and one reset monitor per set.
    const SETS: u32 = packets::dag::Dag::MAX_CHAINS as u32;
    (s.sm_index, s.base_idx, s.size) == (3, 2048, SETS * 128)
        && (m.sm_index, m.base_idx, m.size) == (3, 0, SETS)
}

pub(super) struct Resources {
    pub(super) pool: SyncPool,
    objects: *mut u32,
}

// After a successful exact CG and eight-word counter check, only the
// nonzero words of the retired bank still need a write and a readback.
// A second flight may update only its own disjoint four-word bank.
fn changed_words(second: bool, expected: [u32; 4]) -> impl Iterator<Item = usize> + Clone {
    let first = if second { 4 } else { 0 };
    expected
        .into_iter()
        .enumerate()
        .filter_map(move |(i, value)| (value != 0).then_some(first + i))
}

impl Resources {
    pub(super) fn discover(dev: &Device) -> Result<Self> {
        let api = &dev.api;
        let sob = dev.find(c"g2cf_sos", api.scal_get_so_pool_handle_by_name)?;
        let mon = dev.find(c"g2cf_monitors", api.scal_get_so_monitor_handle_by_name)?;
        Self::from_pools(api, dev.scal, sob, mon)
    }

    pub(super) fn from_pools(api: &Api, scal: Handle, sob: Handle, mon: Handle) -> Result<Self> {
        let mut s = SoPoolInfo::default();
        let mut m = SoPoolInfo::default();
        let mut info = SmInfo::default();
        // SAFETY: the verified LP64 structures receive information from
        // two exclusive SCAL pools on the same live Sync Manager.
        unsafe {
            check("SOB pool", (api.scal_so_pool_get_info)(sob, &mut s))?;
            check(
                "monitor pool",
                (api.scal_monitor_pool_get_info)(mon, &mut m),
            )?;
            check(
                "SM mapping",
                (api.scal_get_sm_info)(scal, SM, &mut info),
            )?;
        }
        eprintln!(
            "SM{} mapped={} SOB {}+{} on SM{} base={:#x}, monitors {}+{} on SM{} base={:#x}",
            info.idx,
            !info.objs.is_null(),
            s.base_idx,
            s.size,
            s.sm_index,
            s.sm_base_addr,
            m.base_idx,
            m.size,
            m.sm_index,
            m.sm_base_addr
        );
        // Accept only the two named private pools
        // reserved by this exact patch, with an aligned SCAL mapping.
        if info.idx != SM
            // The monitor query leaves smBaseAddr unset. Only the SOB
            // query supplies the base. Verify the two SM indices separately.
            || s.sm_base_addr != BASE || !matches!(m.sm_base_addr, 0 | BASE)
            || info.objs.is_null()
            || !info.objs.is_aligned()
            || [(&s, SOB, 8), (&m, MON, 24)]
                .iter()
                .any(|&(p, base, size)| {
                    p.scal != scal
                        || p.sm_index != SM
                        || p.base_idx != base
                        || p.size != size
                })
        {
            return Err("invalid private Sync Manager allocation".into());
        }
        let pool = SyncPool::new(s.sm_base_addr, s.base_idx, s.size, m.base_idx, m.size)?;
        Ok(Self {
            pool,
            objects: info.objs,
        })
    }

    fn arm(&self, api: &Api, fenced: bool) -> Result<()> {
        // All configuration writes happen while the stream is drained.
        // Read back each payload before arming the pair. In the first
        // diagnostic both monitors add one to our third private SOB.
        let diagnostic_sob = (!fenced).then_some(2);
        let plan = self
            .pool
            .monitor_plan(0, 0, 24, Group::Mme, diagnostic_sob)?;
        self.configure(api, plan.configuration())?;
        for &(offset, data) in plan.arms() {
            // SAFETY: Arm only the two private rows checked above.
            unsafe {
                (api.scal_write_mapped_reg)(self.objects.add(offset), data);
            }
        }
        if self.counters() != [0; 3] {
            return Err("unexpected pre-dispatch SOB value".into());
        }
        Ok(())
    }

    pub(super) fn configure(&self, api: &Api, configuration: &[(usize, u32)]) -> Result<()> {
        self.configure_rows(api, configuration, MON)
    }

    // The joined compute eDMA waiter reuses exactly the first seven
    // private rows. Tier B sob_objs_regs.h, Tier A queue status in
    // collective::sm2. Never reconfigure a pending monitor.
    pub(super) fn check_exchange_monitors(&self) -> Result<()> {
        for row in MON..MON + 7 {
            // SAFETY: discovery verified all 24 rows in this SM2 mapping.
            let status = unsafe { self.objects.add(0x12000 / 4 + row as usize).read_volatile() };
            if !g2cf_proto::network::sm2::is_mon_status_idle(status) {
                return Err(format!("compute exchange monitor {row} still active: {status:#x}").into());
            }
        }
        Ok(())
    }

    pub(super) fn save_exchange_monitors(&self) -> Result<Vec<(usize,u32)>> {
        self.check_exchange_monitors()?;
        let mut saved = Vec::with_capacity(28);
        for row in MON..MON + 7 {
            for base in [0x10000, 0x8000, 0xa000, 0xc000] {
                let offset = base / 4 + row as usize;
                // SAFETY: same private configuration words as configure_rows.
                saved.push((offset, unsafe { self.objects.add(offset).read_volatile() }));
            }
        }
        Ok(saved)
    }

    // Resources::discover has checked the whole 8-SOB, 24-monitor pool.
    // Keep the two flight slots disjoint even when the host clears the first
    // bank while the other is incrementing.
    pub(super) fn second_pool(&self) -> Result<SyncPool> {
        Ok(SyncPool::new(BASE, SOB + 4, 4, MON + 8, 8)?)
    }

    pub(super) fn configure_second(&self, api: &Api, configuration: &[(usize, u32)]) -> Result<()> {
        self.configure_rows(api, configuration, MON + 8)
    }

    /// Requires the full raw post-drain check on this bank and exclusive
    /// ownership until a successful return. No publisher can still change it.
    pub(super) fn clear_changed(&self, api: &Api, second: bool, expected: [u32; 4]) -> Result<()> {
        let words = changed_words(second, expected);
        for i in words.clone() {
            // SAFETY: discover checked all eight mapped private SM2 words.
            unsafe { (api.scal_write_mapped_reg)(self.objects.add(SOB as usize + i), 0) };
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        for i in words {
            // SAFETY: exact same drained private words as the writes above.
            if unsafe { self.objects.add(SOB as usize + i).read_volatile() } != 0 {
                return Err("private DAG counter failed to clear".into());
            }
        }
        Ok(())
    }

    pub(super) fn clear_bank(&self, api: &Api, second: bool, edma: [bool; 2]) -> Result<()> {
        let base = if second { 4 } else { 0 };
        for i in base..base + 2 {
            // SAFETY: the exact owning CG target has retired. The other
            // bank has distinct, private SOBs and monitor rows.
            unsafe { (api.scal_write_mapped_reg)(self.objects.add(SOB as usize + i), 0) };
        }
        for (slot, used) in edma.into_iter().enumerate() {
            if used {
                // SAFETY: bank-local eDMA SOB (offsets 2 and 3) retired with this CG target.
                unsafe {
                    (api.scal_write_mapped_reg)(self.objects.add(SOB as usize + base + 2 + slot), 0)
                };
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        if self.all_counters()[base..base + 4] != [0; 4] {
            return Err("flight SOBs did not clear".into());
        }
        Ok(())
    }

    fn configure_rows(&self, api: &Api, configuration: &[(usize, u32)], first: u32) -> Result<()> {
        // Validate all indices before doing any mapped writes.
        let fields = [0x10000 / 4, 0x8000 / 4, 0xa000 / 4, 0xc000 / 4];
        if !matches!(configuration.len(), 8 | 28)
            || configuration
                .iter()
                .enumerate()
                .any(|(i, &(offset, _))| offset != fields[i % 4] + first as usize + i / 4)
        {
            return Err("unexpected private monitor configuration".into());
        }
        for &(offset, data) in configuration {
            // SAFETY: the plan selects only the owned monitor
            // rows within this SCAL mapping. All offsets are in words.
            unsafe {
                let reg = self.objects.add(offset);
                (api.scal_write_mapped_reg)(reg, data);
                if (api.scal_read_mapped_reg)(reg) != data {
                    return Err("monitor readback mismatch".into());
                }
            }
        }
        Ok(())
    }

    // The mixed scheduler owns both ARM writes. Program one payload per
    // producer now, while both named pools are still idle.
    pub(super) fn mixed_monitors(&self, api: &Api) -> Result<()> {
        if self.all_counters() != [0; 8] {
            return Err("busy mixed counters".into());
        }
        let ticket = self.pool.receipt_configuration(0, 0, 2)?;
        let receipt = self.pool.receipt_configuration(1, 1, 4)?;
        self.configure(api, &[ticket, receipt].concat())
    }

    // Only after the exact scheduler and child ACKs, raw totals and both
    // monitor payloads have been verified. No host write can issue a ticket.
    pub(super) fn clear_mixed(&self, api: &Api, expected: [u32; 8]) -> Result<()> {
        if self.all_counters() != expected || expected[5..] != [0; 3] {
            return Err(format!(
                "mixed counters {:?}, expected {expected:?}",
                self.all_counters()
            )
            .into());
        }
        for i in 0..5 {
            // SAFETY: private, idle short SOB pool verified in discover().
            unsafe {
                (api.scal_write_mapped_reg)(self.objects.add(SOB as usize + i), 0);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        if self.all_counters() != [0; 8] {
            return Err("mixed counters failed to clear".into());
        }
        Ok(())
    }

    pub(super) fn clear_compute(&self, api: &Api, secondary_edma: bool) -> Result<()> {
        let zero = g2cf_proto::network::sm2::sob_set(0).expect("zero SOB");
        if secondary_edma {
            // SAFETY: all five rank completions for bank 1 and the full private
            // counter snapshot have been verified after the exact CG drain.
            unsafe { (api.scal_write_mapped_reg)(self.objects.add(SOB as usize + 3), zero) };
        }
        // SAFETY: all five rank completions and the full private counter
        // snapshot have been verified after the exact CG drain.
        unsafe { (api.scal_write_mapped_reg)(self.objects.add(SOB as usize + 2), zero) };
        self.clear_pair(api)
    }

    // Called only after a successful DAG drain and exact counter check.
    pub(super) fn clear_pair(&self, api: &Api) -> Result<()> {
        let zero = g2cf_proto::network::sm2::sob_set(0).expect("zero SOB");
        for i in 0..2 {
            // SAFETY: discovery verified the mapped private SOB range.
            unsafe { (api.scal_write_mapped_reg)(self.objects.add(SOB as usize + i), zero) };
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        if self.all_counters() != [0; 8] {
            return Err("private DAG counters did not clear".into());
        }
        Ok(())
    }

    pub(super) fn all_counters(&self) -> [u32; 8] {
        // SAFETY: discovery requires exactly eight private short SOBs.
        unsafe { std::array::from_fn(|i| self.objects.add(SOB as usize + i).read_volatile()) }
    }

    /// Read only the words selected by `mask` (bit i selects SOB i).
    /// Unselected words are reported as zero.
    pub(super) fn selected_counters(&self, mask: u8) -> [u32; 8] {
        std::array::from_fn(|i| {
            if mask & (1 << i) == 0 {
                0
            } else {
                // SAFETY: discovery requires exactly eight private short SOBs.
                unsafe { self.objects.add(SOB as usize + i).read_volatile() }
            }
        })
    }

    fn counters(&self) -> [u32; 3] {
        // SAFETY: the three short SOBs are in the named DCORE2 pool. SCAL
        // retains the mapped SM objects for the whole synchronous test.
        unsafe { std::array::from_fn(|i| self.objects.add(SOB as usize + i).read_volatile()) }
    }
}

impl Session {
    pub(super) fn inspect_sync(&self) -> Result<()> {
        let sync = Resources::discover(&self.dev)?;
        println!("initial private SOBs {:?}", sync.counters());
        Ok(())
    }

    fn static_page(&mut self, index: u64, group: Group, program: &[u32]) -> Result<Job> {
        let page = self
            .shared_span()?
            .subspan(index.checked_mul(4096).ok_or("page")?, 4096)?;
        let program_bytes = u32::try_from(std::mem::size_of_val(program))?;
        let ecb = packets::static_ecb(program_bytes)?;
        if program_bytes > 2048 || ecb.len() != 128 {
            return Err("static page too large".into());
        }
        let mut image = vec![0u8; 4096];
        for (start, src) in [(0, program), (2304, ecb.as_slice())] {
            for (dst, w) in image[start..].chunks_exact_mut(4).zip(src) {
                dst.copy_from_slice(&w.to_le_bytes());
            }
        }
        self.upload(page, &image)?;
        if self.download(page)? != image {
            return Err("static page mismatch".into());
        }
        Ok(Job {
            group,
            program: page.address(),
            program_bytes,
            context: None,
            ecb: (page.address() + 2304) as u32,
            per_engine: false,
            completions: match group {
                Group::Mme => self.mme.num_completions,
                Group::Tpc => self.tpc.num_completions,
                Group::Edma => return Err("eDMA requires a ranked DAG".into()),
            },
        })
    }

    pub(super) fn drain_tpc_setup(&mut self, mut ccb: packets::Ccb, clear_sob: bool) -> Result<()> {
        let sync = Resources::discover(&self.dev)?;
        if sync.all_counters() != [0; 8] {
            return Err("stale TPC setup signals".into());
        }
        let barrier = self.static_page(0, Group::Tpc, &sync.pool.signal(0)?)?;
        ccb.compute(
            self.compute.info.index,
            self.compute.completion(),
            &[barrier],
        )?;
        self.compute.submit(&self.dev, ccb, 1)?;
        if sync.all_counters() != [24, 0, 0, 0, 0, 0, 0, 0] {
            return Err("incomplete TPC setup broadcast".into());
        }
        if clear_sob {
            sync.clear_pair(&self.dev.api)?;
        }
        Ok(())
    }

    pub(super) fn signal_test(&mut self, fenced: bool) -> Result<()> {
        let sync = Resources::discover(&self.dev)?;
        if sync.counters() != [0, 0, 0] || self.compute.completion().force_order_inc != 1 {
            return Err("unexpected initial sync state".into());
        }
        let producer = self.static_page(0, Group::Tpc, &sync.pool.signal(0)?)?;
        let mut tail = Vec::new();
        if fenced {
            tail.extend(packets::qman_fence3());
        }
        tail.extend(sync.pool.signal(1)?);
        let consumer = self.static_page(1, Group::Mme, &tail)?;
        let mut ccb = self.compute.builder()?;

        ccb.compute(
            self.compute.info.index,
            self.compute.completion(),
            &[producer, consumer],
        )?;
        sync.arm(&self.dev.api, fenced)?;
        let timing = self.compute.submit(&self.dev, ccb, 1)?;
        let counters = sync.counters();
        if counters != [24, 2, if fenced { 0 } else { 2 }] {
            return Err(format!("unexpected private SOBs {counters:?}").into());
        }
        println!(
            "PASS TPC and MME static signals {counters:?} fence3={fenced} CG={} submit+drain {:.3} us",
            self.compute.state.current_value,
            timing.drained.as_secs_f64() * 1e6
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exchange_waiter_refuses_residual_monitors_and_saves_only_owned_rows() {
        let first = 0x12000 / 4 + MON as usize;
        let mut objects = vec![0; first + 24];
        let sync = Resources {
            pool: SyncPool::new(BASE, SOB, 8, MON, 24).unwrap(),
            objects: objects.as_mut_ptr(),
        };
        for (i, word) in objects[..first].iter_mut().enumerate() {
            *word = i as u32;
        }
        objects[first..first + 7].fill(0x200);
        objects[first + 7] = 1;
        let saved = sync.save_exchange_monitors().unwrap();
        assert_eq!(saved.len(), 28);
        for (i, (offset, value)) in saved.into_iter().enumerate() {
            assert_eq!(offset, [0x10000, 0x8000, 0xa000, 0xc000][i % 4] / 4 + MON as usize + i / 4);
            assert_eq!(value, offset as u32);
        }
        for row in MON..MON + 7 {
            let i = 0x12000 / 4 + row as usize;
            for status in [1, 0x200 | 2, 0x400] {
                objects[i] = status;
                assert!(sync.save_exchange_monitors().is_err());
            }
            objects[i] = 0;
        }
        assert!(sync.check_exchange_monitors().is_ok());
    }

    #[test]
    fn clear_only_nonzero_verified_words_of_the_retired_bank() {
        for second in [false, true] {
            for mask in 0..16 {
                let base = usize::from(second) * 4;
                let expected = std::array::from_fn(|i| if mask & (1 << i) == 0 { 0 } else { 5 });
                let words = changed_words(second, expected).collect::<Vec<_>>();
                assert_eq!(
                    words,
                    (base..base + 4)
                        .filter(|&i| mask & (1 << (i - base)) != 0)
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn selected_counters_report_only_the_masked_private_words() {
        // Nonzero neighbours on both sides would expose a wrong offset.
        let mut objects = vec![u32::MAX; SOB as usize + 16];
        let words: [u32; 8] = std::array::from_fn(|i| i as u32 + 1);
        objects[SOB as usize..][..8].copy_from_slice(&words);
        let sync = Resources {
            pool: SyncPool::new(BASE, SOB, 8, MON, 24).unwrap(),
            objects: objects.as_mut_ptr(),
        };
        assert_eq!(sync.all_counters(), words);
        assert_eq!(sync.selected_counters(ALL_SOBS), words);
        for mask in 0..=u8::MAX {
            let expected = std::array::from_fn(|i| if mask & 1 << i == 0 { 0 } else { words[i] });
            assert_eq!(sync.selected_counters(mask), expected, "{mask:#010b}");
        }
    }

    #[test]
    fn chain_capacity_requires_both_scheduler_pools() {
        let sob = SoPoolInfo {
            sm_index: 3,
            base_idx: 2048,
            size: 2048,
            ..Default::default()
        };
        let mon = SoPoolInfo {
            sm_index: 3,
            size: 16,
            ..Default::default()
        };
        assert!(chain_pools_match(&sob, &mon));
        assert!(!chain_pools_match(&SoPoolInfo { size: 2047, ..sob }, &mon));
        assert!(!chain_pools_match(&sob, &SoPoolInfo { size: 15, ..mon }));
        assert!(!chain_pools_match(&SoPoolInfo { sm_index: 2, ..sob }, &mon));
        assert!(!chain_pools_match(&sob, &SoPoolInfo { base_idx: 1, ..mon }));
    }
}
