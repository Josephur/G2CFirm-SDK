// SPDX-License-Identifier: MIT OR Apache-2.0
//! Resident two-tensor copy fixture. Only the HBM patch and generation
//! handshake change between steady launches. All transfers are synchronous.

use super::*;
use crate::runtime::control::Mapping;
use crate::tpc::{self, KERNEL_BYTES};
use g2cf_proto::tpc_indirect::{
    ABI, CAPS, CTRL_OFFSET, Ctrl, MAGIC, MAX_ROWS, MODE_DYNAMIC, MODE_PASSTHROUGH, POOL_BYTES,
    Patch, STATE_BOOT, STATE_READY, TENSOR_BYTES,
};
use std::time::Instant;

const ENGINES: u32 = 24;
const FIRST: u64 = 4;
const STEADY: u64 = 5;
const PATCH_PAGE: u64 = 6;
const SRC: u32 = PAGE as u32;
const DST: u32 = 16 << 20;
const TIMEOUT: Duration = Duration::from_secs(2);
const _: () = assert!(TENSOR_BYTES as u64 == tpc::COPY_BYTES);
const _: () = assert!(TENSOR_BYTES == ENGINES * MAX_ROWS * 256);

// Tier B gaudi2_blocks.h mmDCORE{0..3}_TPC{0..5}_QM_DCCM_BASE.
// Physical ARC identity is distinct from the scheduler's logical rank.
fn dccm(index: u32) -> u64 {
    let i = u64::from(index);
    0x1000_007f_fc00_0000 + i / 6 * 0x20_0000 + i % 6 * 0x1_0000
}

macro_rules! offset {
    ($field:ident) => {
        CTRL_OFFSET + std::mem::offset_of!(Ctrl, $field) as u32
    };
}

fn snapshot(map: &Mapping) -> Ctrl {
    macro_rules! read {
        ($($field:ident),+) => {
            Ctrl { $($field: map.read(offset!($field)),)+ ..Ctrl::default() }
        };
    }
    read!(
        magic,
        abi,
        caps,
        state,
        fault,
        arc,
        rank,
        heartbeat,
        seq,
        ack,
        page,
        pool_lo,
        pool_hi,
        pool_bytes,
        dispatched,
        patched,
        ecr,
        eret,
        efa,
        erstatus,
        last_src_off,
        last_dst_off,
        last_rows,
        last_generation
    )
}

fn check_identity(c: &Ctrl, arc: u32, caps: u32) -> Result<()> {
    if (c.magic, c.abi, c.caps, c.state, c.fault, c.arc) != (MAGIC, ABI, caps, STATE_READY, 0, arc)
        || c.rank >= ENGINES
    {
        return Err(format!(
            "TPC ARC {arc} invalid control: magic={:#x} abi={} caps={:#x} state={} fault={} arc={} rank={} ecr={:#x} eret={:#x} efa={:#x} erstatus={:#x}",
            c.magic, c.abi, c.caps, c.state, c.fault, c.arc, c.rank, c.ecr, c.eret, c.efa, c.erstatus
        ).into());
    }
    Ok(())
}

pub(super) struct Engine {
    caps: u32,
    map: Mapping,
    arc: u32,
    rank: u32,
    heartbeat: u32,
}

impl Engine {
    pub(super) fn discover(dev: &Device, caps: u32) -> Result<Vec<Self>> {
        let mut ranks = 0u32;
        let mut engines = Vec::new();
        for i in 0..ENGINES {
            let arc = 6 + i;
            let map = Mapping::engine(dev, dccm(i))?;
            let start = Instant::now();
            while (map.read(offset!(magic)) == 0 || map.read(offset!(state)) == STATE_BOOT)
                && start.elapsed() < TIMEOUT
            {
                std::thread::sleep(Duration::from_millis(1));
            }
            let c = snapshot(&map);
            check_identity(&c, arc, caps)?;
            if ranks & (1 << c.rank) != 0
                || (c.seq, c.ack, c.dispatched, c.patched, c.last_generation) != (0, 0, 0, 0, 0)
            {
                return Err(format!("TPC ARC {arc} duplicate rank or stale control").into());
            }
            ranks |= 1 << c.rank;
            engines.push(Self {
                caps,
                map,
                arc,
                rank: c.rank,
                heartbeat: c.heartbeat,
            });
        }
        for engine in &mut engines {
            engine.wait_ready(0)?;
        }
        Ok(engines)
    }

    /// Read the entire block, including the reserved tail, for a terminal
    /// V5 report. Only accept_report advances the heartbeat proof.
    pub(super) fn terminal_snapshot(&self) -> Ctrl {
        Ctrl {
            reserved: std::array::from_fn(|i| self.map.read(offset!(reserved) + 4 * i as u32)),
            ..snapshot(&self.map)
        }
    }

    // Terminal V5 reports come from the same physical controllers after
    // Q0 retirement. Never use them to authorize an unacknowledged launch.
    pub(super) fn accept_report(&mut self, c: Ctrl, generation: u32) -> Result<Ctrl> {
        check_identity(&c, self.arc, self.caps)?;
        if c.rank != self.rank
            || c.seq != generation
            || c.ack != generation
            || c.heartbeat == self.heartbeat
            || c.reserved != [0; 8]
        {
            return Err(format!("invalid terminal TPC control on ARC {}: {c:?}", self.arc).into());
        }
        self.heartbeat = c.heartbeat;
        Ok(c)
    }

    // An acknowledgement is insufficient if the ARC has since stopped.
    pub(super) fn wait_ready(&mut self, generation: u32) -> Result<Ctrl> {
        let start = Instant::now();
        loop {
            let c = snapshot(&self.map);
            check_identity(&c, self.arc, self.caps)?;
            if c.rank != self.rank || c.seq != generation || c.ack > generation {
                return Err(format!("TPC ARC {} unexpected rank or sequence", self.arc).into());
            }
            if c.ack == generation && c.heartbeat != self.heartbeat {
                self.heartbeat = c.heartbeat;
                return Ok(c);
            }
            if start.elapsed() >= TIMEOUT {
                return Err(format!(
                    "TPC ARC {} stalled at seq={} ack={} heartbeat={}",
                    self.arc, c.seq, c.ack, c.heartbeat
                )
                .into());
            }
            std::thread::sleep(Duration::from_micros(100));
        }
    }
}

fn config(c: &Ctrl) -> [u32; 4] {
    [c.page, c.pool_lo, c.pool_hi, c.pool_bytes]
}

// Validate the entire cluster before publishing
// anything. The only write after initial setup is the generation doorbell.
pub(super) fn publish(engines: &mut [Engine], cfg: &[u32; 4], generation: u32) -> Result<()> {
    for e in &mut *engines {
        let c = e.wait_ready(generation - 1)?;
        if generation > 1 && config(&c) != *cfg {
            return Err(format!("TPC ARC {} changed pool or page", e.arc).into());
        }
    }
    if generation == 1 {
        for e in &mut *engines {
            for (offset, value) in [
                offset!(page),
                offset!(pool_lo),
                offset!(pool_hi),
                offset!(pool_bytes),
            ]
            .into_iter()
            .zip(*cfg)
            {
                e.map.write(offset, value);
            }
            if config(&snapshot(&e.map)) != *cfg {
                return Err(format!("TPC ARC {} config readback mismatch", e.arc).into());
            }
        }
    }
    for e in &mut *engines {
        e.map.write(offset!(seq), generation);
    }
    for e in engines {
        if config(&e.wait_ready(generation)?) != *cfg {
            return Err(format!("TPC ARC {} acknowledged wrong config", e.arc).into());
        }
    }
    Ok(())
}

struct Layout {
    commands: Span,
    patch: Span,
    code: Span,
    cfg: [u32; 4],
}

impl Layout {
    fn new(pool: Span, shared: Span) -> Result<Self> {
        if pool.bytes() != u64::from(POOL_BYTES)
            || !shared.address().is_multiple_of(PAGE)
            || (pool.address() < shared.address() + shared.bytes()
                && shared.address() < pool.address() + pool.bytes())
        {
            return Err("invalid TPC pool size, alignment or overlap".into());
        }
        let commands = shared.subspan(FIRST * PAGE, 2 * PAGE)?;
        let patch = shared.subspan(PATCH_PAGE * PAGE, PAGE)?;
        let mut arena = Arena::hbm(shared.address(), shared.bytes())?;
        arena.persistent(128 << 10, PAGE)?;
        let code = arena.persistent(KERNEL_BYTES, KERNEL_BYTES)?;
        // Device::allocate verifies the low 32 bits of the hbm_shared VA
        // match its complete, non-wrapping ARC mapping.
        let ctrl = Ctrl {
            page: patch.address() as u32,
            pool_lo: pool.address() as u32,
            pool_hi: (pool.address() >> 32) as u32,
            pool_bytes: POOL_BYTES,
            ..Ctrl::default()
        };
        ctrl.validate_config().map_err(|e| e.to_string())?;
        Ok(Self {
            commands,
            patch,
            code,
            cfg: config(&ctrl),
        })
    }
}

fn cases() -> Result<[Patch; 5]> {
    let make = |generation, mode, src, dst, rows| {
        Patch::new(generation, mode, src, dst, rows).map_err(|e| e.to_string())
    };
    Ok([
        make(1, MODE_PASSTHROUGH, SRC, DST, MAX_ROWS)?,
        make(2, MODE_PASSTHROUGH, SRC, DST, MAX_ROWS)?,
        make(3, MODE_DYNAMIC, 1 << 20, 19 << 20, 1)?,
        make(4, MODE_DYNAMIC, 3 << 20, 17 << 20, 137)?,
        make(5, MODE_DYNAMIC, 2 << 20, 18 << 20, MAX_ROWS)?,
    ])
}

fn check_dispatch(c: &Ctrl, p: &Patch, patched: u32) -> Result<()> {
    if (c.dispatched, c.patched, c.last_generation) != (p.generation, patched, p.generation)
        || (c.last_src_off, c.last_dst_off, c.last_rows) != (p.src_off, p.dst_off, p.rows_per_tpc)
    {
        return Err(format!(
            "TPC ARC {} generation {} readback mismatch: dispatched={} patched={} src={:#x} dst={:#x} rows={} last_generation={}",
            c.arc, p.generation, c.dispatched, c.patched, c.last_src_off, c.last_dst_off,
            c.last_rows, c.last_generation
        ).into());
    }
    Ok(())
}

fn initial_pool() -> Vec<u8> {
    let mut pool = vec![POISON; POOL_BYTES as usize];
    // Different normal BF16 values across every candidate source span.
    // Retain a poison guard before and after the source region.
    let mut seed = 0x3a2d_771bu32;
    for lane in pool[SRC as usize..(15 << 20)].chunks_exact_mut(2) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        lane.copy_from_slice(&(0x3f00 | (seed as u16 & 0x807f)).to_le_bytes());
    }
    pool
}

// Compare every byte, including the original unpatched destination, source
// guards, and all inactive rows of the patched destination.
fn check_pool(initial: &[u8], actual: &[u8], p: &Patch) -> Result<()> {
    if initial.len() != POOL_BYTES as usize || actual.len() != initial.len() {
        return Err("wrong TPC tensor pool readback length".into());
    }
    let src = p.src_off as usize;
    let dst = p.dst_off as usize;
    let len = (p.rows_per_tpc * ENGINES * 256) as usize;
    for (offset, expected) in [
        (0, &initial[..dst]),
        (dst, &initial[src..src + len]),
        (dst + len, &initial[dst + len..]),
    ] {
        let observed = &actual[offset..offset + expected.len()];
        if observed == expected {
            continue;
        }
        if let Some(i) = observed.iter().zip(expected).position(|(a, b)| a != b) {
            return Err(format!(
                "TPC generation {} mismatch at pool byte {:#x}: got {:#04x}, expected {:#04x}",
                p.generation,
                offset + i,
                observed[i],
                expected[i]
            )
            .into());
        }
    }
    Ok(())
}

// A single work descriptor signals compute1's assigned completion SOB.
// The firmware only accepts this range on the third-indexed SM.
fn check_completion(cg: &CompletionGroupInfoV3) -> Result<()> {
    eprintln!(
        "TPC compute1 sm={} sm_base_addr={:#x} sos_base={} sos_num={}",
        cg.sm, cg.sm_base_addr, cg.sos_base, cg.sos_num
    );
    if (cg.sm, cg.sm_base_addr, cg.sos_base, cg.sos_num) != (3, 0x1000_007f_fc70_0000, 1152, 128) {
        return Err("TPC compute1 completion range differs from firmware".into());
    }
    Ok(())
}

impl Session {
    pub(in crate::runtime) fn tpc_live(&mut self, kernel: &[u8], boot_only: bool) -> Result<()> {
        if self.tpc.num_engines != ENGINES || self.tpc.num_completions != ENGINES {
            return Err("expected 24 active TPC engines and 24 completions".into());
        }
        let mut engines = Engine::discover(&self.dev, CAPS)?;
        println!(
            "PASS TPC ARCs 6..29 magic={MAGIC:#x} ABI={ABI} caps={CAPS:#x} ready, unique ranks and advancing heartbeats"
        );
        check_completion(&self.compute.state)?;
        if boot_only {
            return Ok(());
        }
        if kernel.len() != KERNEL_BYTES as usize {
            return Err("expected validated 64 KiB TPC kernel image".into());
        }
        let layout = Layout::new(self.hbm, self.shared_span()?)?;
        let src = self.hbm.address() + u64::from(SRC);
        let dst = self.hbm.address() + u64::from(DST);
        let code = layout.code.address();
        self.upload(layout.code, kernel)?;
        if self.download(layout.code)? != kernel {
            return Err("TPC kernel readback mismatch".into());
        }
        let mut prepare = |index, program: Vec<u32>| {
            self.put_page(
                index,
                Group::Tpc,
                &program,
                &tpc::copy_context(),
                &packets::tpc_ecb((program.len() * 4) as u32)?,
            )
        };
        let warm = prepare(FIRST, tpc::first_copy_program(src, dst, code)?)?;
        let steady = prepare(STEADY, tpc::copy_program(src, dst, code)?)?;
        let commands = self.download(layout.commands)?;
        let initial = initial_pool();
        self.upload(
            self.hbm.subspan(0, u64::from(DST))?,
            &initial[..DST as usize],
        )?;
        let destination = self
            .hbm
            .subspan(u64::from(DST), u64::from(POOL_BYTES - DST))?;
        let mut page = [0u8; PAGE as usize];
        self.upload(layout.patch, &page)?;
        let patch = layout.patch.subspan(0, 64)?;
        let mut patched = 0;
        for p in cases()? {
            self.upload(destination, &initial[DST as usize..])?;
            page[..64].copy_from_slice(&p.encode());
            self.upload(patch, &page[..64])?;
            if self.download(layout.patch)? != page {
                return Err("TPC patch page readback mismatch".into());
            }
            publish(&mut engines, &layout.cfg, p.generation)?;
            let job = if p.generation == 1 { warm } else { steady };
            eprintln!(
                "checking TPC generation {} mode={} rows/TPC={}",
                p.generation, p.mode, p.rows_per_tpc
            );
            let elapsed = self.execute(&[job])?.drained;
            patched += u32::from(p.mode == MODE_DYNAMIC);
            for e in &mut engines {
                let c = e.wait_ready(p.generation)?;
                if config(&c) != layout.cfg {
                    return Err(format!("TPC ARC {} changed config during dispatch", e.arc).into());
                }
                check_dispatch(&c, &p, patched)?;
            }
            check_pool(&initial, &self.download(self.hbm)?, &p)?;
            if self.download(layout.commands)? != commands
                || self.download(layout.code)? != kernel
                || self.download(layout.patch)? != page
            {
                return Err("TPC command pages, kernel or patch changed during dispatch".into());
            }
            println!(
                "PASS TPC generation={} mode={} src={:#x} dst={:#x} rows/TPC={} patched={} exact + guards, 24 acknowledgements and counters, unchanged ECB/WD/program, {:.3} us submit+drain",
                p.generation,
                p.mode,
                p.src_off,
                p.dst_off,
                p.rows_per_tpc,
                patched,
                elapsed.as_secs_f64() * 1e6
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_firmware_completion_range_is_accepted() {
        let cg = CompletionGroupInfoV3 {
            sm: 3,
            sm_base_addr: 0x1000_007f_fc70_0000,
            sos_base: 1152,
            sos_num: 128,
            ..CompletionGroupInfoV3::default()
        };
        check_completion(&cg).unwrap();
        for bad in [
            CompletionGroupInfoV3 { sm: 2, ..cg },
            CompletionGroupInfoV3 {
                sm_base_addr: 0,
                ..cg
            },
            CompletionGroupInfoV3 {
                sos_base: 1024,
                ..cg
            },
            CompletionGroupInfoV3 { sos_num: 127, ..cg },
        ] {
            assert!(check_completion(&bad).is_err());
        }
    }

    #[test]
    fn physical_mapping_and_identity_are_independent_of_logical_rank() {
        assert_eq!(dccm(0), 0x1000_007f_fc00_0000);
        assert_eq!(dccm(5), 0x1000_007f_fc05_0000);
        assert_eq!(dccm(6), 0x1000_007f_fc20_0000);
        assert_eq!(dccm(23), 0x1000_007f_fc65_0000);
        let good = Ctrl {
            magic: MAGIC,
            abi: ABI,
            caps: CAPS,
            state: STATE_READY,
            arc: 6,
            rank: 23,
            ..Ctrl::default()
        };
        check_identity(&good, 6, CAPS).unwrap();
        for bad in [
            Ctrl { magic: 0, ..good },
            Ctrl { abi: 0, ..good },
            Ctrl { caps: 1, ..good },
            Ctrl {
                state: STATE_BOOT,
                ..good
            },
            Ctrl { fault: 1, ..good },
            Ctrl { arc: 7, ..good },
            Ctrl { rank: 24, ..good },
        ] {
            assert!(check_identity(&bad, 6, CAPS).is_err());
        }
    }

    #[test]
    fn shared_layout_preserves_commands_and_prefetch() {
        let pool = Arena::hbm(0x1001_6000_8000_0000, POOL_BYTES.into())
            .unwrap()
            .backing();
        let shared = Arena::hbm(0x1001_6000_5000_1000, 1 << 20)
            .unwrap()
            .backing();
        let layout = Layout::new(pool, shared).unwrap();
        assert_eq!(layout.cfg[0], 0x5000_7000);
        assert_eq!(layout.commands.address() + 2 * PAGE, layout.patch.address());
        assert!(layout.code.address() >= shared.address() + (128 << 10));
        assert_eq!(layout.code.address() % KERNEL_BYTES, 0);
        assert!(shared.contains(layout.code));
        assert_eq!(
            layout.code.address() as u32,
            (layout.cfg[0] - 0x6000 + 0x2ffff) & 0xffff_0000
        );
        assert!(Layout::new(pool, pool).is_err());
        assert!(Layout::new(pool, shared.subspan(0, 128 << 10).unwrap()).is_err());
        assert!(
            Layout::new(
                pool,
                Arena::hbm(0x1001_6000_6000_0000, 1 << 20)
                    .unwrap()
                    .backing()
            )
            .is_err()
        );
        let high = Arena::hbm(0x1001_6000_5ffa_b000, 1 << 20)
            .unwrap()
            .backing();
        assert!(Layout::new(pool, high).is_err());
    }

    #[test]
    fn all_cases_have_guarded_writes_and_generation_specific_counters() {
        let initial = initial_pool();
        let mut actual = initial.clone();
        let mut patched = 0;
        for (index, p) in cases().unwrap().iter().enumerate() {
            assert_eq!(p.generation as usize, index + 1);
            if index < 2 {
                assert_eq!(
                    (p.mode, p.src_off, p.dst_off, p.rows_per_tpc),
                    (MODE_PASSTHROUGH, SRC, DST, MAX_ROWS)
                );
            } else {
                assert_eq!(p.mode, MODE_DYNAMIC);
                assert_ne!(p.src_off, SRC);
                assert_ne!(p.dst_off, DST);
                patched += 1;
            }
            let src = p.src_off as usize;
            let dst = p.dst_off as usize;
            let count = p.rows_per_tpc as usize * 24 * 128 * 2;
            assert!(src >= SRC as usize && src + TENSOR_BYTES as usize <= 15 << 20);
            assert!(dst >= DST as usize && dst + (TENSOR_BYTES as usize) < initial.len());
            actual[dst..dst + count].copy_from_slice(&initial[src..src + count]);
            check_pool(&initial, &actual, p).unwrap();
            if index == 2 {
                for bad in [
                    src,
                    DST as usize,
                    dst - 1,
                    dst,
                    dst + count - 1,
                    dst + count,
                ] {
                    actual[bad] ^= 1;
                    assert!(check_pool(&initial, &actual, p).is_err());
                    actual[bad] ^= 1;
                }
            }
            actual[dst..dst + count].fill(POISON);
            let c = Ctrl {
                dispatched: p.generation,
                patched,
                last_generation: p.generation,
                last_src_off: p.src_off,
                last_dst_off: p.dst_off,
                last_rows: p.rows_per_tpc,
                ..Ctrl::default()
            };
            check_dispatch(&c, p, patched).unwrap();
            for stale in [
                Ctrl { dispatched: 0, ..c },
                Ctrl {
                    patched: patched + 1,
                    ..c
                },
                Ctrl {
                    last_generation: 0,
                    ..c
                },
                Ctrl { last_rows: 0, ..c },
                Ctrl {
                    last_src_off: 0,
                    ..c
                },
                Ctrl {
                    last_dst_off: 0,
                    ..c
                },
            ] {
                assert!(check_dispatch(&stale, p, patched).is_err());
            }
        }
    }
}
