// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exclusive short SOB and monitor pools for testing the static QMAN path.
use super::*;
use crate::packets::{self, Group, Job, SyncPool};
use crate::scal::{SmInfo, SoPoolInfo};

const SM: u32 = 2;
const SOB: u32 = 512;
const MON: u32 = 640;
const BASE: u64 = 0x1000_007f_fc50_0000;

pub(super) struct Resources {
    pub(super) pool: SyncPool,
    objects: *mut u32,
}

impl Resources {
    pub(super) fn discover(dev: &Device) -> Result<Self> {
        let api = &dev.api;
        let sob = dev.find(c"g2cf_sos", api.scal_get_so_pool_handle_by_name)?;
        let mon = dev.find(c"g2cf_monitors", api.scal_get_so_monitor_handle_by_name)?;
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
                (api.scal_get_sm_info)(dev.scal, SM, &mut info),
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
        // TODO(rusty-bends-overhaul): Accept only the two named private pools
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
                    p.scal != dev.scal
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
        // Only these two complete payloads are used in a stock session.
        // Validate all indices before doing any mapped writes.
        let fields = [0x10000 / 4, 0x8000 / 4, 0xa000 / 4, 0xc000 / 4];
        if configuration.len() != 8
            || configuration
                .iter()
                .enumerate()
                .any(|(i, &(offset, _))| offset != fields[i % 4] + MON as usize + i / 4)
        {
            return Err("unexpected private monitor configuration".into());
        }
        for &(offset, data) in configuration {
            // SAFETY: the plan selects only the two owned monitor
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

    // Called only after a successful DAG drain and exact counter check.
    pub(super) fn clear_pair(&self, api: &Api) -> Result<()> {
        for i in 0..2 {
            // SAFETY: discovery verified the mapped private SOB range.
            unsafe { (api.scal_write_mapped_reg)(self.objects.add(SOB as usize + i), 0) };
        }
        if self.all_counters() != [0; 8] {
            return Err("private DAG counters did not clear".into());
        }
        Ok(())
    }

    pub(super) fn all_counters(&self) -> [u32; 8] {
        // SAFETY: discovery requires exactly eight private short SOBs.
        unsafe { std::array::from_fn(|i| self.objects.add(SOB as usize + i).read_volatile()) }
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
