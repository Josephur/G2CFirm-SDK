// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fill a Compact command arena to its last page. The same routed graph runs
//! from the bottom, across 16 MiB marks from 64 MiB upward and just below the
//! kernel window. Without a kernel, routed trains end on the last page itself.
//! Every output is compared with values computed on the host.
use super::*;

const MIB: u64 = 1 << 20;
const MIXED_STAGES: usize = 4;
// Below the 16 pages of a packed image, so the first one crosses the mark.
const LEAD_PAGES: usize = 8;
const ROWS: usize = 60;
const ROW: usize = 384;
// First ARC address behind the default 128 MiB pool, and the end of region 5.
const DEFAULT_POOL_END: u32 = 0x5a00_0000;
const REGION_END: u64 = 0x6000_0000;

/// Pinned MME image under test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaImage {
    Compact,
    Reports,
    SramB,
}

impl ArenaImage {
    pub(super) fn open(self, config: DagConfig) -> Result<DagSession> {
        match self {
            Self::Compact => DagSession::open_compact_mme(config),
            Self::Reports => DagSession::open_compact_mme_reports(config),
            Self::SramB => DagSession::open_compact_mme_sram_b(config),
        }
    }
}

/// Largest arena in a total allocation of `mib`, setup pages included.
pub(super) fn shared_bytes(mib: u64) -> Result<u64> {
    if !(1..=224).contains(&mib) {
        return Err("expected a shared allocation of 1 to 224 MiB".into());
    }
    Ok(mib * MIB - ((224 << 20) - MAX_COMPACT_WIDE_SHARED_BYTES))
}

/// First pages at 16 MiB marks from 64 MiB, below the last 1,024 pages.
fn marks(total: usize) -> Vec<usize> {
    (64..224)
        .step_by(16)
        .map(|mib| (mib * MIB / 4096) as usize)
        .filter(|mark| mark + 1024 < total)
        .collect()
}

/// ARC address range of a program. The SDK checked the low-word alias.
fn arc_range(p: &PreparedDag) -> (u32, u64) {
    let start = p.command_span().address() as u32;
    (start, u64::from(start) + p.command_span().bytes())
}

#[derive(Clone, Copy, Debug)]
enum Policy {
    Windowed,
    Mixed,
    Reused,
}
const POLICIES: [Policy; 3] = [Policy::Windowed, Policy::Mixed, Policy::Reused];

struct Placed {
    policy: Policy,
    first: usize,
    program: PreparedDag,
}

fn next_page(s: &DagSession) -> usize {
    s.total_command_pages() - s.free_command_pages()
}

fn place(s: &mut DagSession, d: &Data<'_>, policy: Policy) -> Result<Placed> {
    let first = next_page(s);
    let mut bound = 0;
    let bind = |b: &DagBinder<'_>| {
        let nodes = d.bind(b, 0..MIXED_STAGES)?;
        bound = Dag::command_pages_upper_bound(&nodes)?;
        Ok(nodes)
    };
    let program = match policy {
        Policy::Windowed => s.prepare_windowed(bind),
        Policy::Mixed => s.prepare_mixed_pipeline(bind),
        Policy::Reused => s.prepare_reused_contexts(bind),
    }?;
    let pages = program.command_pages();
    if pages > bound || next_page(s) != first + pages {
        return Err(format!("{policy:?} used {pages} pages, bound {bound}").into());
    }
    let (start, end) = arc_range(&program);
    println!("ARENA {policy:?} pages={first}+{pages} bound={bound} arc={start:#x}..{end:#x}");
    Ok(Placed {
        policy,
        first,
        program,
    })
}

impl Placed {
    fn run(&self, s: &mut DagSession, d: &Data<'_>, seed: u32) -> Result<()> {
        let input = source(seed);
        s.upload(d.writer.routes, &d.initial_routes())?;
        s.upload(d.writer.source, &encode_slots(&input))?;
        for buf in [d.stock, d.aux.routes, d.out] {
            s.upload(buf, &vec![POISON; buf.bytes() as usize])?;
        }
        let r = s.run(&self.program)?;
        let stock = (0..MIXED_STAGES).map(prefix).sum::<usize>() as u32;
        if r.sobs[..2] != self.program.counters()
            || (r.mme_patched, r.mme_skipped, r.mme_passthrough)
                != (16 * MIXED_STAGES as u32, 0, stock)
        {
            return Err(format!("{:?} at page {}: {r:?}", self.policy, self.first).into());
        }
        d.check(s, &input, MIXED_STAGES)
            .map(|_| ())
            .map_err(|e| format!("{:?} at page {}: {e}", self.policy, self.first).into())
    }
}

/// Independent one-row products, two pages each under the per-node policy.
struct Fill {
    rows: ResidentBuffer,
    out: ResidentBuffer,
    programs: Vec<(usize, PreparedDag)>,
}

impl Fill {
    fn value(program: usize, row: usize, i: usize) -> [u8; 2] {
        bf16_exact_i32(((program * 31 + row * 7 + i) % 251) as i32 - 125)
    }

    fn new(s: &mut DagSession) -> Result<Self> {
        Ok(Self {
            rows: s.alloc_hbm((ROWS * 128) as u64)?,
            out: s.alloc_hbm((ROWS * ROW) as u64)?,
            programs: vec![],
        })
    }

    fn nodes(&self, identity: ResidentBuffer, count: usize) -> Result<Vec<Node>> {
        (0..count)
            .map(|i| {
                let c = self.out.subspan((i * ROW) as u64, 256)?;
                Ok(Node {
                    op: Operation::Fp32(Fp32Gemm::new(
                        1,
                        64,
                        64,
                        BLayout::Kn,
                        Bf16Matrix::new(self.rows.address() + 128 * i as u64, 128, 64),
                        Bf16Matrix::new(identity.address(), 8192, 64),
                        Fp32Matrix::new(c.address(), 256, 64),
                    )?),
                    after: vec![],
                })
            })
            .collect()
    }

    /// One fused product takes one page, so an odd gap can be closed.
    fn one_page(&mut self, s: &mut DagSession, identity: ResidentBuffer) -> Result<()> {
        let nodes = self.nodes(identity, 1)?;
        let p = s.prepare_mixed_pipeline(|_| Ok(nodes))?;
        if p.command_pages() != 1 {
            return Err("unexpected single product size".into());
        }
        self.programs.push((1, p));
        Ok(())
    }

    fn until(&mut self, s: &mut DagSession, identity: ResidentBuffer, page: usize) -> Result<()> {
        while next_page(s) + 2 <= page {
            let count = ((page - next_page(s)) / 2).min(ROWS);
            let nodes = self.nodes(identity, count)?;
            let p = s.prepare(|_| Ok(nodes))?;
            if p.command_pages() != 2 * count {
                return Err("unexpected filler size".into());
            }
            self.programs.push((count, p));
        }
        Ok(())
    }

    fn run(&self, s: &mut DagSession) -> Result<()> {
        for (id, (count, p)) in self.programs.iter().enumerate() {
            let rows: Vec<u8> = (0..ROWS)
                .flat_map(|r| (0..64).flat_map(move |i| Self::value(id, r, i)))
                .collect();
            s.upload(self.rows, &rows)?;
            s.upload(self.out, &[POISON; ROWS * ROW])?;
            s.run(p)?;
            let mut want = vec![POISON; ROWS * ROW];
            for r in 0..*count {
                for i in 0..64 {
                    let v = Self::value(id, r, i);
                    want[r * ROW + 4 * i..][..4].copy_from_slice(&[0, 0, v[0], v[1]]);
                }
            }
            if s.download(self.out)? != want {
                return Err(format!("filler {id} output mismatch").into());
            }
        }
        Ok(())
    }
}

pub(super) fn check(mut s: DagSession, d: Data<'_>, free: usize, image: ArenaImage) -> Result<()> {
    if image != ArenaImage::Compact {
        s.set_mme_completion_reports(true)?;
    }
    let total = s.total_command_pages();
    let mut fill = Fill::new(&mut s)?;
    let mut placed = Vec::new();
    for policy in POLICIES {
        placed.push(place(&mut s, &d, policy)?);
    }
    for (i, mark) in marks(total).into_iter().enumerate() {
        fill.until(&mut s, d.identity, mark - LEAD_PAGES)?;
        for j in 0..POLICIES.len() {
            let p = place(&mut s, &d, POLICIES[(i + j) % POLICIES.len()])?;
            if j == 0 && !(p.first < mark && p.first + p.program.command_pages() > mark) {
                return Err(format!("no image crosses page {mark}").into());
            }
            placed.push(p);
        }
    }
    // Leave room for the largest bound, then close the gap with fillers.
    fill.until(&mut s, d.identity, total - 1024)?;
    for policy in POLICIES {
        placed.push(place(&mut s, &d, policy)?);
    }
    // An ordered pair of launches takes five pages.
    let mut odd = None;
    if !s.free_command_pages().is_multiple_of(2) {
        let dst = [0, 128].map(|o| d.aux.routes.subspan(GUARD as u64 + o, 64));
        let [a, b] = dst;
        let (a, b) = (a?, b?);
        let p = s.prepare(|binder| {
            Ok(vec![
                Node {
                    op: d.aux.publish(binder, a, 1)?,
                    after: vec![],
                },
                Node {
                    op: d.aux.publish(binder, b, 2)?,
                    after: vec![0],
                },
            ])
        })?;
        odd = Some(p);
    }
    fill.until(&mut s, d.identity, total)?;
    if s.free_command_pages() != 0 {
        return Err(format!("{} pages left", s.free_command_pages()).into());
    }
    let wide = placed
        .iter()
        .filter(|p| arc_range(&p.program).0 >= DEFAULT_POOL_END)
        .count();
    println!(
        "ARENA image={image:?} shared={} pages={total} routed={} above_default_pool={wide} fillers={} free=0",
        s.shared_bytes(),
        placed.len(),
        fill.programs.len()
    );
    // The top group starts at most 1,024 pages below the kernel window.
    if s.shared_bytes() >= 136 * MIB && wide == 0 {
        return Err("no routed program above the default pool".into());
    }
    // A full arena refuses more work and changes nothing.
    let before = s.completions();
    if s.prepare(|_| Ok(vec![d.tail(1, d.stock, vec![])?])).is_ok()
        || s.stage_kernel(d.writer.kernel).is_ok()
        || s.completions() != before
        || s.free_command_pages() != 0
    {
        return Err("a full arena accepted more work".into());
    }
    for p in &placed {
        s.verify_program(&p.program)?;
    }
    for round in 0..3u32 {
        let mut order: Vec<_> = placed.iter().collect();
        if round % 2 == 1 {
            order.reverse();
        }
        for (i, p) in order.into_iter().enumerate() {
            p.run(&mut s, &d, 17 * round + i as u32)?;
        }
    }
    fill.run(&mut s)?;
    // Alternate the lowest and highest image, then recheck every byte.
    for i in 0..8 {
        let p = if i % 2 == 0 {
            &placed[0]
        } else {
            &placed[placed.len() - 1]
        };
        p.run(&mut s, &d, 100 + i)?;
    }
    let routed = placed.len();
    let all = placed
        .into_iter()
        .map(|p| p.program)
        .chain(fill.programs.into_iter().map(|(_, p)| p))
        .chain(odd);
    for p in all {
        s.verify_program(&p)?;
        s.release(p)?;
    }
    s.check_kernel_image(d.writer.code, &d.writer.kernel.image())?;
    s.restore_mme_passthrough()?;
    if s.free_command_pages() != free
        || s.mme_counters()?
            .ok_or("missing MME pair")?
            .iter()
            .any(|c| c.mode != 0 || c.flags != 0 || c.fault_code != 0)
    {
        return Err("arena cleanup failed".into());
    }
    s.close()?;
    println!("PASS arena image={image:?} routed={routed} recovered={free} mode zero");
    Ok(())
}

/// Two routed trains whose route words the host writes, so no kernel window
/// takes the top of the arena.
struct Trains {
    a: ResidentBuffer,
    bank: ResidentBuffer,
    routes: ResidentBuffer,
    out: ResidentBuffer,
}

impl Trains {
    const COUNT: usize = 2;

    fn nodes(&self, b: &DagBinder<'_>) -> Result<Vec<Node>> {
        (0..Self::COUNT)
            .map(|i| {
                Ok(Node {
                    op: Operation::CompactMme(b.compact_train(
                        SHAPE.k,
                        SHAPE.n,
                        1,
                        8,
                        &[(8, SHAPE.input)],
                        self.a.span(),
                        self.bank.span(),
                        16,
                        SHAPE.stride() as u32,
                        self.out
                            .subspan((i * TRAIN_PITCH + GUARD) as u64, (8 * ROW_BYTES) as u64)?,
                        self.routes.subspan(32 * i as u64, 32)?,
                    )?),
                    after: i.checked_sub(1).into_iter().collect(),
                })
            })
            .collect()
    }

    fn run(&self, s: &mut DagSession, ds: &ExactDataset, p: &PreparedDag, seed: u32) -> Result<()> {
        let mut routes = source(seed);
        routes.truncate(8 * Self::COUNT);
        // Leave one slot per train empty, at a position that moves.
        for i in 0..Self::COUNT {
            routes[8 * i + (seed as usize + i) % 8] = Default::default();
        }
        let words = encode_slots(&routes);
        s.upload(self.routes, &words)?;
        s.upload(self.out, &vec![POISON; self.out.bytes() as usize])?;
        let r = s.run(p)?;
        let start = arc_range(p).0;
        let skipped = Self::COUNT as u32;
        if r.sobs[..2] != p.counters()
            || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (7 * skipped, skipped, 0)
        {
            return Err(format!("trains at {start:#x}: {r:?}").into());
        }
        let mut want = vec![POISON; self.out.bytes() as usize];
        for (i, slots) in routes.chunks_exact(8).enumerate() {
            let c = ds.expected_c(SHAPE, 1, &[(8, SHAPE.input)], slots);
            want[i * TRAIN_PITCH + GUARD..][..c.len()].copy_from_slice(&c);
        }
        if s.download(self.out)? != want || s.download(self.routes)? != words {
            return Err(format!("trains at {start:#x} output mismatch").into());
        }
        Ok(())
    }
}

/// Fill an arena without a kernel window. Routed trains run from the first
/// page, across each mark and from the last page of the allocation.
pub fn compact_arena_edge_check(image: ArenaImage, mib: u64) -> Result<()> {
    let mut s = image.open(DagConfig {
        hbm_bytes: 64 << 20,
        shared_bytes: shared_bytes(mib)?,
    })?;
    if image != ArenaImage::Compact {
        s.set_mme_completion_reports(true)?;
    }
    let total = s.total_command_pages();
    if total as u64 * 4096 != s.shared_bytes() {
        return Err("command pages do not cover the arena".into());
    }
    let ds = build_dataset(SHAPE);
    let trains = Trains {
        a: s.alloc_sram(8 * u64::from(SHAPE.k) * 2)?,
        bank: s.alloc_hbm((16 * SHAPE.stride()) as u64)?,
        routes: s.alloc_compact_routes((32 * Trains::COUNT) as u64)?,
        out: s.alloc_sram((Trains::COUNT * TRAIN_PITCH) as u64)?,
    };
    s.upload(trains.a, &ds.build_a(SHAPE, 8, 1))?;
    ds.upload_bank(&mut s, trains.bank, SHAPE, 16)?;
    let identity = s.alloc_hbm(8192)?;
    let mut weights = vec![0; 8192];
    for i in 0..64 {
        weights[130 * i..130 * i + 2].copy_from_slice(&bf16_exact_i32(1));
    }
    s.upload(identity, &weights)?;
    let mut fill = Fill::new(&mut s)?;
    let mut placed = vec![s.prepare_windowed(|b| trains.nodes(b))?];
    let pages = placed[0].command_pages();
    for mark in marks(total) {
        fill.until(&mut s, identity, mark - pages / 2)?;
        let first = next_page(&s);
        placed.push(s.prepare_windowed(|b| trains.nodes(b))?);
        if first >= mark || next_page(&s) <= mark {
            return Err(format!("no trains cross page {mark}").into());
        }
    }
    if !(total - pages - next_page(&s)).is_multiple_of(2) {
        fill.one_page(&mut s, identity)?;
    }
    fill.until(&mut s, identity, total - pages)?;
    placed.push(s.prepare_windowed(|b| trains.nodes(b))?);
    for p in &placed {
        let (start, end) = arc_range(p);
        println!("ARENA trains pages={} arc={start:#x}..{end:#x}", p.command_pages());
    }
    let end = arc_range(&placed[placed.len() - 1]).1;
    if s.free_command_pages() != 0 || (mib == 224 && end != REGION_END) {
        return Err(format!(
            "{} pages left, last program ends at {end:#x}",
            s.free_command_pages()
        )
        .into());
    }
    for round in 0..4u32 {
        let mut order: Vec<_> = placed.iter().collect();
        if round % 2 == 1 {
            order.reverse();
        }
        for (i, p) in order.into_iter().enumerate() {
            trains.run(&mut s, &ds, p, 17 * round + i as u32)?;
        }
    }
    fill.run(&mut s)?;
    trains.run(&mut s, &ds, &placed[placed.len() - 1], 5)?;
    let routed = placed.len();
    let fillers = fill.programs.len();
    let all = placed
        .into_iter()
        .chain(fill.programs.into_iter().map(|(_, p)| p));
    for p in all {
        s.verify_program(&p)?;
        s.release(p)?;
    }
    s.restore_mme_passthrough()?;
    if s.free_command_pages() != total
        || s.mme_counters()?
            .ok_or("missing MME pair")?
            .iter()
            .any(|c| c.mode != 0 || c.flags != 0 || c.fault_code != 0)
    {
        return Err("arena cleanup failed".into());
    }
    s.close()?;
    println!(
        "PASS arena edge image={image:?} routed={routed} fillers={fillers} last={end:#x} recovered={total}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packets::dag::Fusion;
    use crate::runtime::dag::session::tests::OfflineCompactState;

    // The page arithmetic that the device run relies on.
    #[test]
    fn routed_images_cross_each_mark_and_fit_below_the_kernel() {
        static TEXT: [u8; 64] = [0; 64];
        let spec = KernelSpec {
            text_sha384: g2cf_proto::crypto::sha384(&TEXT),
            operands: &[Operand::Input(Element::U32), Operand::Output(Element::U32)],
            scalar_words: 3,
            validate: SPEC.validate,
        };
        let kernel = spec
            .authenticate_u32_slice(Kernel::binary(&TEXT).unwrap(), SLICE)
            .unwrap();
        let mut st = OfflineCompactState::new(64 << 20, 4 << 20);
        let code = st.stage(&kernel);
        let source = st.alloc_hbm(256).unwrap();
        let route_end = target(STAGES - 1) + 64;
        let writer = |routes| Writer {
            kernel: &kernel,
            code,
            source,
            routes,
        };
        let data = Data {
            additions: |i| extra(i % STAGES),
            route_end,
            writer: writer(st.alloc_compact_routes(8192).unwrap()),
            aux: writer(
                st.alloc_hbm((2 * GUARD + STAGES * AUX_STRIDE) as u64)
                    .unwrap(),
            ),
            a: st.alloc_sram(8 * u64::from(SHAPE.k) * 2).unwrap(),
            bank: st.alloc_hbm((16 * SHAPE.stride()) as u64).unwrap(),
            identity: st.alloc_hbm(8192).unwrap(),
            ds: build_dataset(SHAPE),
            stock: st
                .alloc_sram((2 * GUARD + STAGES * STOCK_STRIDE) as u64)
                .unwrap(),
            out: st.alloc_sram((STAGES * OUTPUT_STRIDE) as u64).unwrap(),
        };
        let nodes = data.bind(&st.binder(), 0..MIXED_STAGES).unwrap();
        let bound = Dag::command_pages_upper_bound(&nodes).unwrap();
        let pages = POLICIES.map(|policy| {
            let policy = match policy {
                Policy::Windowed => None,
                Policy::Mixed => Some(Fusion::MixedPipeline),
                Policy::Reused => Some(Fusion::ReusedContexts),
            };
            st.pages_with(&nodes, policy).unwrap()
        });
        println!("routed pages {pages:?}, bound {bound}");
        assert!(pages.iter().all(|&p| p > LEAD_PAGES + 1 && p <= bound));
        // The windowed image comes first at the top and needs its full bound.
        assert!(bound <= 1024 && pages.iter().sum::<usize>() < 1024);
    }

    #[test]
    fn marks_and_sizes_cover_both_pools() {
        let pages = |mib| (shared_bytes(mib).unwrap() / 4096) as usize;
        assert_eq!(shared_bytes(128).unwrap(), MAX_COMPACT_SHARED_BYTES);
        assert_eq!(shared_bytes(224).unwrap(), MAX_COMPACT_WIDE_SHARED_BYTES);
        assert!(shared_bytes(0).is_err() && shared_bytes(225).is_err());
        let at = |mib: usize| mib * 256;
        assert_eq!(marks(pages(128)), [64, 80, 96, 112].map(at));
        let wide = marks(pages(224));
        assert_eq!(wide.len(), 10);
        // The image at 128 MiB starts below the end of the default pool.
        assert!(wide.contains(&at(128)) && wide.contains(&at(208)));
        const { assert!(LEAD_PAGES > 3) };
    }

    #[test]
    fn trains_without_a_kernel_can_cross_a_mark_and_end_the_arena() {
        let mut st = OfflineCompactState::new(64 << 20, 4 << 20);
        let trains = Trains {
            a: st.alloc_sram(8 * u64::from(SHAPE.k) * 2).unwrap(),
            bank: st.alloc_hbm((16 * SHAPE.stride()) as u64).unwrap(),
            routes: st.alloc_compact_routes(64).unwrap(),
            out: st.alloc_sram((2 * TRAIN_PITCH) as u64).unwrap(),
        };
        let nodes = trains.nodes(&st.binder()).unwrap();
        let pages = st.pages_with(&nodes, None).unwrap();
        println!("train pages {pages}");
        assert!((2..LEAD_PAGES).contains(&pages));
        let fill = Fill {
            rows: st.alloc_hbm((ROWS * 128) as u64).unwrap(),
            out: st.alloc_hbm((ROWS * ROW) as u64).unwrap(),
            programs: vec![],
        };
        let identity = st.alloc_hbm(8192).unwrap();
        let one = fill.nodes(identity, 1).unwrap();
        assert_eq!(st.prepare_mixed(&one, true).unwrap().command_pages(), 1);
    }
}
