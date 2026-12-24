// SPDX-License-Identifier: MIT OR Apache-2.0
use super::work::{ADD, Fill, HBM, ROUTES, Result, SLOT, SRAM, Work, descriptors, space, tensors};
use g2cf_exec::{
    kernel::Kernel,
    runtime::{
        self,
        dag::{
            CompactSetupPolicy, DagConfig, DagSession, PreparedDag, ProfiledRun, ResidentBuffer,
            RunReport,
        },
    },
    tpc::Cache,
};
use std::{path::Path, time::Duration};

const CONFIG: DagConfig = DagConfig {
    hbm_bytes: HBM + (8 << 20),
    shared_bytes: 32 << 20,
};
const ROUNDS: usize = 64;
/// Programs of each kind in one timed sequence.
const PAIRS: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Owner {
    Stock,
    Compact,
    Reports,
    SramB,
}

impl Owner {
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "stock" => Self::Stock,
            "compact" => Self::Compact,
            "reports" => Self::Reports,
            "sram-b" => Self::SramB,
            _ => return Err("OWNER is one of stock, compact, reports, sram-b".into()),
        })
    }

    fn open(self) -> Result<DagSession> {
        match self {
            Self::Stock => DagSession::open(CONFIG),
            Self::Compact => DagSession::open_compact_mme(CONFIG),
            Self::Reports => DagSession::open_compact_mme_reports(CONFIG),
            Self::SramB => DagSession::open_compact_mme_sram_b(CONFIG),
        }
    }

    /// Setups to test, as completion reports and retained profiles.
    fn modes(self) -> &'static [(bool, bool)] {
        match self {
            Self::Stock | Self::Compact => &[(false, false)],
            Self::Reports | Self::SramB => &[(false, false), (true, false), (true, true)],
        }
    }
}

/// Check the image and the SCAL override without opening the device.
pub fn preflight(owner: Owner) -> Result<()> {
    match owner {
        Owner::Stock => runtime::preflight()?,
        Owner::Compact => runtime::dag_compact_preflight()?,
        Owner::Reports => runtime::dag_report_preflight()?,
        Owner::SramB => runtime::dag_sram_b_preflight()?,
    }
    println!("PASS preflight");
    Ok(())
}

struct Bench {
    s: DagSession,
    work: Work,
    data: ResidentBuffer,
    slot: ResidentBuffer,
    windowed: PreparedDag,
    routed: Vec<PreparedDag>,
    /// Descriptors per engine of the windowed graph.
    descriptors: u32,
    /// Command pages before any program.
    free: usize,
}

fn same(got: &[u8], want: &[u8], what: &str) -> Result<()> {
    if got == want {
        return Ok(());
    }
    let bad = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let at = got.iter().zip(want).position(|(a, b)| a != b);
    Err(format!("{what}: {bad} bytes differ, first {at:?}").into())
}

impl Bench {
    fn new(owner: Owner, routed_first: bool) -> Result<Self> {
        preflight(owner)?;
        let text = ADD.emit()?;
        let auth = ADD.authenticate(Kernel::binary(&text)?)?;
        let mut s = owner.open()?;
        let data = s.alloc_hbm_aligned(HBM, 4096)?;
        let sram = s.alloc_sram_aligned(SRAM, 4096)?;
        // On a Compact owner the reused scratch shares the window of the
        // run tables, where the owner tracks every write.
        let (slot, routes) = if owner == Owner::Stock {
            (s.alloc_hbm(SLOT)?, s.alloc_hbm(ROUTES)?)
        } else {
            (
                s.alloc_compact_routes(SLOT)?,
                s.alloc_compact_routes(ROUTES)?,
            )
        };
        let code = s.stage_kernel(&auth)?;
        let mut work = Work::new(data.span(), sram.span(), slot.span(), routes.span());

        let reuse = [slot.span()];
        let free = s.free_command_pages();
        // Bind both graphs before preparing either, for equal offsets.
        let mut windowed = None;
        s.prepare_tiled_windows_reusing(&reuse, |b| {
            let nodes = work.windowed(|views, bias| {
                let (rows, bytes) = (tensors(views)?, views[0].bytes());
                b.tpc_launch(code, &auth, &rows, &[bias], space(bytes), Cache::Prefetch)
            })?;
            windowed = Some(b.with_tiled_reuse(nodes, &reuse)?);
            Err("bound only".into())
        })
        .err()
        .filter(|e| e.to_string() == "bound only")
        .ok_or("the windowed graph did not bind")?;
        let windowed = windowed.ok_or("no windowed graph")?;
        let descriptors = descriptors(&windowed);
        let graphs = work.routed()?;
        s.upload(routes, &work.words)?;
        let trains = |s: &mut DagSession| -> Result<Vec<PreparedDag>> {
            if owner == Owner::Stock {
                return Ok(vec![]);
            }
            let [mixed, single] = graphs.clone();
            // Only the windowed policy refuses a train, before any change.
            let pages = s.free_command_pages();
            let why = s.prepare_tiled_windows(|_| Ok(single.clone())).err();
            let why = why.ok_or("a train joined a windowed graph")?.to_string();
            if !why.contains("exclude Compact MME") || s.free_command_pages() != pages {
                return Err(format!("unexpected refusal: {why}").into());
            }
            Ok(vec![
                s.prepare_mixed_pipeline(|_| Ok(mixed))?,
                s.prepare(|_| Ok(single))?,
            ])
        };
        let mut routed = if routed_first {
            trains(&mut s)?
        } else {
            vec![]
        };
        let windowed = s.prepare_tiled_windows_reusing(&reuse, |_| Ok(windowed))?;
        if !routed_first {
            routed = trains(&mut s)?;
        }
        if windowed.uses_compact_mme() || windowed.window_increments().len() < 2 {
            return Err("expected a stock program of several windows".into());
        }
        println!(
            "PREPARED windows={:?} pages={} of {free}, routed credits={:?}",
            windowed.window_increments(),
            windowed.command_pages(),
            routed.iter().map(|p| p.increments()).collect::<Vec<_>>()
        );
        for (i, &(at, bytes, fill)) in work.regions.iter().enumerate() {
            if !matches!(fill, Fill::Window | Fill::Routed) {
                s.upload_range(data, at, &fill.bytes(bytes, i as u32))?;
            }
        }
        Ok(Self {
            s,
            work,
            data,
            slot,
            windowed,
            routed,
            descriptors,
            free,
        })
    }

    fn outputs(&self, kind: Fill) -> Vec<(u64, u64)> {
        let regions = self.work.regions.iter().filter(|r| r.2 == kind);
        regions.map(Work::padded).collect()
    }

    /// Fill the outputs of one kind and their pads with fixed noise.
    fn poison(&mut self, kind: Fill) -> Result<()> {
        for (at, bytes) in self.outputs(kind) {
            self.s
                .upload_range(self.data, at, &kind.bytes(bytes, at as u32))?;
        }
        if kind == Fill::Window {
            self.s.upload(self.slot, &kind.bytes(SLOT, 5))?;
        }
        Ok(())
    }

    /// The outputs of one kind with their pads, and the final scratch.
    fn read(&mut self, kind: Fill) -> Result<Vec<u8>> {
        let mut all = vec![];
        for (at, bytes) in self.outputs(kind) {
            all.extend(self.s.download_range(self.data, at, bytes)?);
        }
        if kind == Fill::Window {
            all.extend(self.s.download(self.slot)?);
        }
        Ok(all)
    }

    fn inputs_unchanged(&mut self) -> Result<()> {
        for (i, &(at, bytes, fill)) in self.work.regions.iter().enumerate() {
            if !matches!(fill, Fill::Window | Fill::Routed) {
                let got = self.s.download_range(self.data, at, bytes)?;
                same(&got, &fill.bytes(bytes, i as u32), "input")?;
            }
        }
        Ok(())
    }

    fn program(&self, i: usize) -> &PreparedDag {
        self.routed.get(i).unwrap_or(&self.windowed)
    }

    /// Patched, skipped and passed descriptors that program `i` must show.
    fn expected(&self, i: usize) -> [u32; 3] {
        let stock = [0, 0, self.descriptors];
        if i < self.routed.len() {
            self.work.counts[i]
        } else {
            stock
        }
    }

    /// Run a sequence, compare its reports and both MME cores' counters.
    fn run(&mut self, order: &[usize], stream: bool) -> Result<Vec<RunReport>> {
        let before = self.s.mme_counters()?;
        let programs: Vec<_> = order
            .iter()
            .map(|&i| self.routed.get(i).unwrap_or(&self.windowed))
            .collect();
        let reports: Vec<_> = match (stream, &programs[..]) {
            (false, [one]) => vec![self.s.run(one)?],
            (false, all) => self.s.run_sequence(all)?,
            (true, all) => {
                let profile = self.s.run_sequence_streamed(all)?;
                profile.runs.iter().map(|r| r.report).collect()
            }
        };
        let after = self.s.mme_counters()?;
        let mut total = [0; 3];
        for (&i, r) in order.iter().zip(&reports) {
            let want = self.expected(i);
            if [r.mme_patched, r.mme_skipped, r.mme_passthrough] != want
                || r.sobs[..2] != self.program(i).counters()
                || r.sobs[2..] != [0; 6]
            {
                return Err(format!("program {i}: {r:?}, expected {want:?}").into());
            }
            total = [0, 1, 2].map(|j| total[j] + want[j]);
        }
        for (x, y) in before.iter().flatten().zip(after.iter().flatten()) {
            // A drained cursor reset between programs adds no descriptor.
            let got = [
                y.patched_count.wrapping_sub(x.patched_count),
                y.skipped_count.wrapping_sub(x.skipped_count),
                y.passthrough_count.wrapping_sub(x.passthrough_count),
            ];
            if got != total || y.fault_code != 0 {
                return Err(format!("core {}: {got:?}, expected {total:?}", y.arc_num).into());
            }
        }
        Ok(reports)
    }

    fn setup(&mut self, (reports, profiles): (bool, bool)) -> Result<()> {
        if self.routed.is_empty() {
            return Ok(());
        }
        self.s.evict_compact_profiles()?;
        if self.s.supports_compact_profiles() {
            self.s.set_mme_completion_reports(reports)?;
        }
        if profiles {
            let all: Vec<_> = self.routed.iter().collect();
            self.s.install_compact_profiles(&all)?;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        self.setup((false, false))?;
        self.inputs_unchanged()?;
        for p in std::iter::once(self.windowed).chain(self.routed) {
            self.s.verify_program(&p)?;
            self.s.release(p)?;
        }
        if self.s.free_command_pages() != self.free {
            return Err("command pages retained".into());
        }
        self.s.close()
    }
}

const FILES: [(Fill, &str); 2] = [(Fill::Window, "windowed.bin"), (Fill::Routed, "routed.bin")];

/// Run only the programs of one kind and keep or compare their outputs.
pub fn save(owner: Owner, dir: &Path) -> Result<()> {
    let mut bench = Bench::new(owner, true)?;
    let (kind, name) = FILES[usize::from(owner != Owner::Stock)];
    let order: &[usize] = if owner == Owner::Stock { &[2] } else { &[0, 1] };
    let mut kept: Option<Vec<u8>> = std::fs::read(dir.join(name)).ok();
    for _ in 0..2 {
        bench.poison(kind)?;
        bench.run(order, false)?;
        let got = bench.read(kind)?;
        match &kept {
            Some(want) => same(&got, want, name)?,
            None => std::fs::write(dir.join(name), &got)?,
        }
        println!("SAVED {name} bytes={}", got.len());
        kept = Some(got);
    }
    bench.finish()?;
    println!("PASS save");
    Ok(())
}

/// Alternate all programs on one owner and compare every output with the
/// files of the separate owners.
pub fn check(owner: Owner, dir: &Path) -> Result<()> {
    let want = FILES.map(|(kind, name)| std::fs::read(dir.join(name)).map(|v| (kind, v)));
    let [windowed, routed] = want;
    let want = [windowed?, routed?];
    // 0 and 1 are routed, 2 is windowed.
    const ORDERS: [&[usize]; 5] = [
        &[0, 1],
        &[2],
        &[1, 0],
        &[0, 2, 1, 2, 2, 0, 1],
        &[2, 1, 2, 0],
    ];
    for routed_first in [true, false] {
        let mut bench = Bench::new(owner, routed_first)?;
        let mut compared = 0;
        for &mode in owner.modes() {
            for policy in [CompactSetupPolicy::default(), CompactSetupPolicy::NONE] {
                bench.setup(mode)?;
                bench.s.set_compact_setup_policy(policy)?;
                for stream in [false, true] {
                    for order in ORDERS {
                        for (kind, _) in &want {
                            bench.poison(*kind)?;
                        }
                        bench.run(order, stream)?;
                        for (kind, want) in &want {
                            let ran = order.contains(&2) == (*kind == Fill::Window);
                            if ran || order.len() > 2 {
                                let got = bench.read(*kind)?;
                                same(&got, want, &format!("{mode:?} {order:?}"))?;
                                compared += want.len();
                            }
                        }
                    }
                }
                println!(
                    "CHECK routed_first={routed_first} reports={} profiles={} policy={} runs={}",
                    mode.0,
                    mode.1,
                    if policy == CompactSetupPolicy::NONE {
                        "none"
                    } else {
                        "default"
                    },
                    2 * ORDERS.iter().map(|o| o.len()).sum::<usize>()
                );
            }
        }
        bench.finish()?;
        println!("COMPARED {compared} bytes");
    }
    println!("PASS check");
    Ok(())
}

fn median(mut v: Vec<Duration>) -> f64 {
    v.sort_unstable();
    let mid = v.len() / 2;
    (v[mid].as_nanos() + v[(v.len() - 1) / 2].as_nanos()) as f64 / 2000.0
}

/// The windowed graph alone, and on a Compact owner the price of a switch.
pub fn time(owner: Owner) -> Result<()> {
    let mut bench = Bench::new(owner, true)?;
    let short = bench.work.short()?;
    let short = bench.s.prepare_tiled_windows(|_| Ok(short))?;
    for &mode in owner.modes() {
        bench.setup(mode)?;
        let label = format!("{},{}", u8::from(mode.0), u8::from(mode.1));
        let mut calls: [Vec<Duration>; 2] = Default::default();
        for _ in 0..ROUNDS {
            let p = bench.s.run_sequence_profiled(&[&bench.windowed])?;
            calls[0].push(p.runs[0].report.submit_to_drain);
            calls[1].push(p.wall);
        }
        let [drain, wall] = calls.map(median);
        println!("WINDOWED {label},{drain:.1},{wall:.1}");
        let Some(routed) = bench.routed.first() else {
            continue;
        };
        // Equal work in each arm. Both end on the windowed program, so one
        // starts with a switch and then makes 15 or one more.
        let alternate: Vec<_> = (0..2 * PAIRS)
            .map(|i| if i % 2 == 0 { routed } else { &short })
            .collect();
        let blocks: Vec<_> = (0..2 * PAIRS)
            .map(|i| if i < PAIRS { routed } else { &short })
            .collect();
        bench.s.run_sequence(&blocks)?;
        for round in 0..ROUNDS {
            for pos in 0..2 {
                let arm = pos ^ (round & 1);
                let programs = if arm == 0 { &alternate } else { &blocks };
                let p = bench.s.run_sequence_profiled(programs)?;
                let sum = |kind: usize, f: fn(&ProfiledRun) -> Duration| -> u128 {
                    let runs = p.runs.iter().zip(programs);
                    runs.filter(|(_, q)| usize::from(!q.uses_compact_mme()) == kind)
                        .map(|(r, _)| f(r).as_nanos())
                        .sum()
                };
                println!(
                    "ROW {label},{round},{pos},{},{},{},{},{},{}",
                    ["alternate", "blocks"][arm],
                    p.wall.as_nanos(),
                    sum(0, |r| r.host.mme_setup),
                    sum(1, |r| r.host.mme_setup),
                    sum(0, |r| r.report.submit_to_drain),
                    sum(1, |r| r.report.submit_to_drain),
                );
            }
        }
    }
    bench.s.release(short)?;
    bench.finish()?;
    println!("PASS time");
    Ok(())
}
