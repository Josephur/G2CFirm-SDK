// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compare instruction fetch widths and entry placement on stock TPC lists.
use super::*;
use crate::tpc::{KERNEL_BYTES, KernelWindow};
use g2cf_proto::crypto::sha384;

mod packing;
pub use packing::tpc_packing_sweep;

fn sub_spec() -> crate::tpc::KernelSpec<'static> {
    crate::tpc::KernelSpec {
        text_sha384: [
            0x7d, 0x3e, 0x69, 0xd4, 0x08, 0x39, 0xa7, 0xe3, 0xd1, 0x7f, 0x11, 0x9b, 0x5a, 0x1a,
            0xdd, 0x2e, 0x9a, 0x44, 0xa5, 0x18, 0xba, 0xc3, 0xd9, 0x5c, 0xaf, 0x89, 0x67, 0x77,
            0xdb, 0xcd, 0xa8, 0xd5, 0x0a, 0x92, 0x52, 0x06, 0xba, 0xc5, 0xe9, 0x68, 0x6c, 0xbc,
            0x15, 0x94, 0x68, 0x3f, 0x2f, 0xc5,
        ],
        ..BF16_ADD
    }
}

/// Compare full-window and size-selected fetches with one and 24 active
/// workers. Both arms use identical code slots and guarded input addresses.
pub fn tpc_fetch_sweep(add: &Path, route: &Path, reverse: bool) -> Result<()> {
    let (a, r) = (fs::read(add)?, fs::read(route)?);
    let add = BF16_ADD.authenticate(Kernel::binary(&a)?)?;
    let route = U32_ROUTE.authenticate(Kernel::binary(&r)?)?;
    let control_add = BF16_ADD
        .authenticate(Kernel::binary(&a)?)?
        .with_full_prefetch();
    let control_route = U32_ROUTE
        .authenticate(Kernel::binary(&r)?)?
        .with_full_prefetch();

    // Both inputs have passed their independent text pins. Populate the
    // upper half of a full add image with a different, unreachable stream.
    // The first kernel terminates before it, even on a one-box launch.
    let mut large = add.image();
    let upper = KERNEL_BYTES as usize / 2;
    if a.len() > upper || r.len() > upper {
        return Err("fetch control requires two short kernels".into());
    }
    for slot in large[upper..].chunks_exact_mut(r.len()) {
        slot.copy_from_slice(&r);
    }
    let mut spec = BF16_ADD;
    spec.text_sha384 = sha384(&large);
    let primer = spec.authenticate(Kernel::binary(&large)?)?;

    let mut s = DagSession::open(DagConfig::default())?;
    let x = s.stage_kernel(&add)?;
    let y = s.stage_kernel(&route)?;
    let z = s.stage_kernel(&primer)?;
    let rows = s.alloc_hbm(((N + 2) * PITCH) as u64)?;
    let free = s.free_command_pages();
    for single in [true, false] {
        let grid = if single { Grid::One } else { Grid::All };
        for (name, alternate, prime) in [
            ("upper-half", true, true),
            ("resident", false, false),
            ("alternating", true, false),
        ] {
            let fixture = |kernels| Fixture {
                kernels,
                rows,
                alternate,
            };
            let full = fixture([(x, &control_add), (y, &control_route)]);
            let auto = fixture([(x, &add), (y, &route)]);
            let first = prime.then_some((z, &primer));
            let plans = [
                s.prepare_tpc_trains(|b| full.bind_grid(b, N, grid, first))?,
                s.prepare_tpc_trains(|b| auto.bind_grid(b, N, grid, first))?,
            ];
            for p in &plans {
                if p.tpc_train_lengths() != [8, 8, 8] || p.counters() != [0, 48] {
                    return Err("unexpected instruction-fetch schedule".into());
                }
            }
            println!("TPC fetch {name}, active={}", if single { 1 } else { 24 });
            Comparison {
                labels: ["full", "auto"],
                rows,
                pitch: PITCH,
                workers: [3 * 24; 2],
                mme_wds: 0,
                timed: !prime,
                reverse,
            }
            .run_with_samples(
                &mut s,
                &plans,
                |seed| auto.trial(N, seed),
                |step, host, drain| {
                    println!(
                        "FETCH pair={step} full_ns={} auto_ns={} full_drain_ns={} auto_drain_ns={}",
                        host[0].as_nanos(),
                        host[1].as_nanos(),
                        drain[0].as_nanos(),
                        drain[1].as_nanos()
                    );
                },
            )?;
            for p in plans {
                s.verify_program(&p)?;
                s.release(p)?;
            }
            for (code, kernel) in [(x, &add), (y, &route), (z, &primer)] {
                s.check_kernel_image(code, &kernel.image())?;
            }
            if s.free_command_pages() != free {
                return Err("instruction-fetch command pages leaked".into());
            }
            println!("PASS {name} CG {:?}", s.completions());
        }
    }
    s.close()
}

/// Compare separate slots with one shared slot for two different argument
/// contracts. Vary the entry at the head and the active worker set.
pub fn tpc_window_sweep(add: &Path, route: &Path, reverse: bool) -> Result<()> {
    let (a, r) = (fs::read(add)?, fs::read(route)?);
    let add = BF16_ADD.authenticate(Kernel::binary(&a)?)?;
    let route = U32_ROUTE.authenticate(Kernel::binary(&r)?)?;
    let mut s = DagSession::open(DagConfig::default())?;
    let x = s.stage_kernel(&add)?;
    let y = s.stage_kernel(&route)?;
    let rows = s.alloc_hbm(((N + 2) * PITCH) as u64)?;
    let separate = Fixture {
        kernels: [(x, &add), (y, &route)],
        rows,
        alternate: true,
    };
    for (offset, route_first) in [(1024, false), (4096, true), (16384, false), (31872, true)] {
        let layout = if route_first {
            [(0, &route), (offset, &add)]
        } else {
            [(0, &add), (offset, &route)]
        };
        // Preserve the original separate-vs-shared control. The coverage
        // sweep isolates the cost of re-fetching after a shrink.
        let window = KernelWindow::new(&layout)?.with_growth_prefetch();
        let (a, b) = (window.entry(&add)?, window.entry(&route)?);
        let z = s.stage_kernel(&a)?;
        let shared = Fixture {
            kernels: [(z, &a), (z, &b)],
            rows,
            alternate: true,
        };
        for grid in [Grid::One, Grid::All, Grid::Resize] {
            let comparison = EntryComparison {
                arms: [&separate, &shared],
                labels: ["separate", "shared"],
                series: "WINDOW",
                primer: [None; 2],
                reverse,
            };
            println!("TPC window offset={offset} route_first={route_first} grid={grid:?}");
            comparison.run(&mut s, grid)?;
            for (code, kernel) in [(x, &add), (y, &route), (z, &a)] {
                s.check_kernel_image(code, &kernel.image())?;
            }
            println!("PASS TPC window CG {:?}", s.completions());
        }
    }
    s.close()
}

/// Compare re-fetching on growth with carrying validated worker coverage
/// across a shrinking grid. Both plans use the very same code and data.
pub fn tpc_coverage_sweep(add: &Path, route: &Path, sub: &Path, reverse: bool) -> Result<()> {
    let text = fs::read(sub)?;
    let sub = sub_spec().authenticate(Kernel::binary(&text)?)?;
    let (a, r) = (fs::read(add)?, fs::read(route)?);
    let add = BF16_ADD.authenticate(Kernel::binary(&a)?)?;
    let route = U32_ROUTE.authenticate(Kernel::binary(&r)?)?;
    let mut s = DagSession::open(DagConfig::default())?;
    let rows = s.alloc_hbm(((N + 2) * PITCH) as u64)?;
    for (offset, route_first) in [(4096, true), (32768, false), (49152, true), (64384, false)] {
        let layout = if route_first {
            [(0, &route), (offset, &add)]
        } else {
            [(0, &add), (offset, &route)]
        };
        let stale = if route_first {
            [(0, &route), (offset, &sub)]
        } else {
            [(0, &sub), (offset, &route)]
        };
        let other = KernelWindow::extended(&stale)?;
        let primer = other.entry(&sub)?;
        let first = s.stage_kernel(&primer)?;
        let cold = KernelWindow::extended(&layout)?.with_growth_prefetch();
        let shared = KernelWindow::extended(&layout)?;
        let (ac, rc) = (cold.entry(&add)?, cold.entry(&route)?);
        let (aw, rw) = (shared.entry(&add)?, shared.entry(&route)?);
        let code = s.stage_kernel(&aw)?;
        let control = Fixture {
            kernels: [(code, &ac), (code, &rc)],
            rows,
            alternate: true,
        };
        let reuse = Fixture {
            kernels: [(code, &aw), (code, &rw)],
            rows,
            alternate: true,
        };
        for grid in [Grid::Resize, Grid::Partial, Grid::Varying, Grid::Grow] {
            let comparison = EntryComparison {
                arms: [&control, &reuse],
                labels: ["refetch", "reuse"],
                series: "COVERAGE",
                primer: [matches!(grid, Grid::Grow).then_some((first, &primer)); 2],
                reverse,
            };
            println!("TPC coverage offset={offset} route_first={route_first} grid={grid:?}");
            comparison.run(&mut s, grid)?;
            s.check_kernel_image(code, &aw.image())?;
            s.check_kernel_image(first, &primer.image())?;
            println!("PASS TPC coverage CG {:?}", s.completions());
        }
    }
    s.close()
}

struct EntryComparison<'a> {
    arms: [&'a Fixture<'a>; 2],
    labels: [&'static str; 2],
    series: &'static str,
    primer: [Option<(StagedKernel, &'a Authenticated<'a>)>; 2],
    reverse: bool,
}

impl EntryComparison<'_> {
    fn run(&self, s: &mut DagSession, grid: Grid) -> Result<()> {
        let free = s.free_command_pages();
        let [a, b] = self.arms;
        let plans = [
            s.prepare_tpc_trains(|binder| a.bind_grid(binder, N, grid, self.primer[0]))?,
            s.prepare_tpc_trains(|binder| b.bind_grid(binder, N, grid, self.primer[1]))?,
        ];
        for p in &plans {
            if p.tpc_train_lengths() != [8, 8, 8] || p.counters() != [0, 48] {
                return Err("unexpected instruction window schedule".into());
            }
            s.verify_program(p)?;
        }
        let [old, new] = self.labels;
        Comparison {
            labels: self.labels,
            rows: a.rows,
            pitch: PITCH,
            workers: [3 * 24; 2],
            mme_wds: 0,
            timed: true,
            reverse: self.reverse,
        }
        .run_with_samples(
            s,
            &plans,
            |seed| a.trial(N, seed),
            |step, host, drain| {
                println!(
                    "{} pair={step} {old}_ns={} {new}_ns={} {old}_drain_ns={} {new}_drain_ns={}",
                    self.series,
                    host[0].as_nanos(),
                    host[1].as_nanos(),
                    drain[0].as_nanos(),
                    drain[1].as_nanos(),
                );
            },
        )?;
        for p in plans {
            s.verify_program(&p)?;
            s.release(p)?;
        }
        if s.free_command_pages() != free {
            return Err("instruction-window command pages leaked".into());
        }
        Ok(())
    }
}
