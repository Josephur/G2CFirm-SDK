// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fill a stock command arena to its last page and run everything in it.
//! Mixed FP32 chains sit at both ends, across each checked mark and directly
//! above it. Distinct one-row BF16 products occupy every other page.
use super::{
    chain::{self, Chain},
    panels::Result,
};
use g2cf_exec::{
    packets::dag::{Node, Operation},
    runtime::dag::{
        CommandFootprint, DagCandidate, DagConfig, DagSession, MAX_STOCK_SHARED_BYTES,
        MAX_STOCK_WIDE_SHARED_BYTES, PreparedDag, ResidentBuffer, StockCommandPlan,
    },
    tpc::{Authenticated, KERNEL_BYTES},
};
use g2cf_mme_desc::{Bf16Matrix, Gemm};
use std::io::Read;

const PAGE: usize = 4096;
const MIB_PAGES: usize = 256;
const SETUP_BYTES: u64 = 2 * PAGE as u64;
const HBM_BYTES: u64 = 128 << 20;
const REGION_END: u64 = 0x6000_0000;
/// Marks in MiB of arena, below the requested size.
const MARKS: [usize; 9] = [64, 96, 127, 128, 144, 160, 192, 208, 223];

const SLOT: usize = 512;
const GUARD: usize = 128;
const W: usize = 128;
const ROW: usize = 2 * W;
/// Products per program, two command pages each.
const GROUP: usize = 48;

const SHORT: Chain = Chain {
    width: 128,
    count: 48,
    depth: 4,
};
const LONG: Chain = Chain {
    width: 64,
    count: 1,
    depth: 65,
};

/// Arena bytes in a total allocation of `mib`, setup pages included.
fn arena_bytes(mib: u64) -> Result<u64> {
    let total = mib.checked_mul(1 << 20).ok_or("size overflow")?;
    Ok(total.checked_sub(SETUP_BYTES).ok_or("size too small")?)
}

fn pages(command_pages: usize) -> CommandFootprint {
    CommandFootprint {
        command_pages,
        kernel_windows: 0,
    }
}

/// Complete choices ending at the default pool and at the wide pool.
fn offers() -> Result<[StockCommandPlan; 3]> {
    let count = |bytes: u64| (bytes / PAGE as u64) as usize;
    let small = StockCommandPlan::new_wide(pages(MIB_PAGES), u64::MAX)?;
    let mut standard = small;
    let mut wide = small;
    if !standard.try_include(pages(count(MAX_STOCK_SHARED_BYTES) - MIB_PAGES))?
        || !wide.try_include(pages(count(MAX_STOCK_WIDE_SHARED_BYTES) - MIB_PAGES))?
    {
        return Err("plan refused".into());
    }
    Ok([small, standard, wide])
}

fn inputs(rows: usize) -> Vec<u8> {
    let mut data = vec![0; SLOT * rows];
    for (i, slot) in data.chunks_exact_mut(SLOT).enumerate() {
        for (j, z) in slot.chunks_exact_mut(2).enumerate() {
            let value = match j {
                64 => (1 + i % 128) as f32,
                65 => (1 + i / 128) as f32,
                66..=191 => ((i * 173 + j * 67 + 9) % 251) as f32 - 125.0,
                _ => {
                    z.copy_from_slice(&(i as u16 ^ (j as u16).wrapping_mul(40507)).to_le_bytes());
                    continue;
                }
            };
            z.copy_from_slice(&value.to_le_bytes()[2..]);
        }
    }
    data
}

fn products(first: usize, count: usize, [a, b, c]: [u64; 3]) -> Result<Vec<Node>> {
    let matrix = |base| Bf16Matrix::new(base, ROW as u64, W as u32);
    (first..first + count)
        .map(|i| {
            let at = (i * SLOT + GUARD) as u64;
            let b = Bf16Matrix::new(b + GUARD as u64, (W * ROW) as u64, W as u32);
            let g = Gemm::bf16(1, W as u32, W as u32, matrix(a + at), b, matrix(c + at))?;
            Ok(Node {
                op: Operation::Gemm(g),
                after: vec![],
            })
        })
        .collect()
}

/// Each row times a shared identity. Expected outputs equal the inputs,
/// guards included. Rows without a program keep their inverted poison.
struct Rows {
    buffers: [ResidentBuffer; 3],
    images: [Vec<u8>; 3],
    programs: Vec<PreparedDag>,
    used: usize,
}

impl Rows {
    fn new(s: &mut DagSession, rows: usize) -> Result<Self> {
        let a = inputs(rows);
        let mut b = vec![0x58; W * ROW + 2 * GUARD];
        b[GUARD..GUARD + W * ROW].fill(0);
        for j in 0..W {
            let at = GUARD + j * (ROW + 2);
            b[at..at + 2].copy_from_slice(&[0x80, 0x3f]);
        }
        let mut c = a.clone();
        for slot in c.chunks_exact_mut(SLOT) {
            slot[GUARD..GUARD + ROW].iter_mut().for_each(|z| *z = !*z);
        }
        let images = [a, b, c];
        let mut buffers = vec![];
        for image in &images {
            let buf = s.alloc_hbm_aligned(image.len() as u64, PAGE as u64)?;
            s.upload(buf, image)?;
            buffers.push(buf);
        }
        let rows = Self {
            buffers: buffers.try_into().map_err(|_| "buffer count")?,
            images,
            programs: vec![],
            used: 0,
        };
        rows.check(s)?;
        Ok(rows)
    }

    fn prepare(&self, s: &mut DagSession, count: usize) -> Result<PreparedDag> {
        let nodes = products(self.used, count, self.buffers.map(|b| b.address()))?;
        s.prepare(|_| Ok(nodes))
    }

    /// Add programs until fewer than two pages remain below `left` free ones.
    fn fill(&mut self, s: &mut DagSession, base: u64, left: usize) -> Result<()> {
        loop {
            let spare = s
                .free_command_pages()
                .checked_sub(left)
                .ok_or("passed the requested mark")?;
            let count = (spare / 2).min(GROUP);
            if count == 0 {
                return Ok(());
            }
            let first = next_page(s);
            let p = self.prepare(s, count)?;
            if p.command_pages() != 2 * count {
                return Err(format!("{count} products used {} pages", p.command_pages()).into());
            }
            check_position(&p, base, first)?;
            self.used += count;
            self.programs.push(p);
        }
    }

    fn run(&mut self, s: &mut DagSession) -> Result<()> {
        for (i, p) in self.programs.iter().enumerate().rev() {
            s.verify_program(p)?;
            let before = s.completions();
            let r = s.run(p)?;
            if r.compute_increments != p.increments()
                || r.sobs[..2] != p.counters()
                || r.sobs[2..] != [0; 6]
                || s.completions() != [before[0] + u64::from(p.increments()), before[1], before[2]]
                || (r.mme_patched, r.mme_skipped) != (0, 0)
                || r.mme_passthrough as usize * 2 != p.command_pages()
            {
                return Err(format!("completion mismatch for program {i}: {r:?}").into());
            }
        }
        let [a, _, c] = &mut self.images;
        c[..self.used * SLOT].copy_from_slice(&a[..self.used * SLOT]);
        self.check(s)
    }

    fn check(&self, s: &mut DagSession) -> Result<()> {
        for (i, (image, buf)) in self.images.iter().zip(self.buffers).enumerate() {
            let got = s.download(buf)?;
            if got != *image {
                let at = got.iter().zip(image).position(|(x, y)| x != y);
                return Err(format!("row buffer {i} differs at byte {at:?}").into());
            }
        }
        Ok(())
    }
}

fn next_page(s: &DagSession) -> usize {
    s.total_command_pages() - s.free_command_pages()
}

fn check_position(p: &PreparedDag, base: u64, page: usize) -> Result<()> {
    let span = p.command_span();
    if span.address() != base + (page * PAGE) as u64
        || span.bytes() != (p.command_pages() * PAGE) as u64
    {
        return Err(format!("program is not at page {page}").into());
    }
    Ok(())
}

/// Only products, with no code window above them. The last command page is
/// the last page of the shared pool.
fn products_only(s: &mut DagSession) -> Result<()> {
    let total = s.total_command_pages();
    let mut rows = Rows::new(s, total / 2)?;
    let first = rows.prepare(s, 1)?;
    let base = first.command_span().address();
    s.release(first)?;
    rows.fill(s, base, 0)?;
    let end = base + (total * PAGE) as u64;
    if s.free_command_pages() != 0 {
        return Err("arena is not full".into());
    }
    rows.run(s)?;
    rows.programs.iter().try_for_each(|p| s.verify_program(p))?;
    println!(
        "CHECKED products base={base:#x} end={end:#x} region_end={} pages={total} rows={}",
        end as u32 as u64 == REGION_END,
        rows.used
    );
    Ok(())
}

fn exercise(s: &mut DagSession, auth: &Authenticated<'_>) -> Result<()> {
    let raw = s.total_command_pages();
    let k = s.stage_kernel(auth)?;
    let total = s.total_command_pages();
    let mut rows = Rows::new(s, total / 2)?;
    let bytes = SHORT.space().max(LONG.space());
    let low_data = s.alloc_hbm_aligned(bytes, PAGE as u64)?;
    let high_data = s.alloc_hbm_aligned(bytes, PAGE as u64)?;

    let low = SHORT.bind(s, low_data, k, auth)?;
    let base = low.command_span().address();
    let code = k.span().address();
    if code != base + (total * PAGE) as u64 || !(16..32).contains(&(raw - total)) {
        return Err("unexpected split between commands and code".into());
    }
    println!(
        "ARENA bytes={} base={base:#x} code={code:#x} raw={raw} usable={total}",
        s.shared_bytes()
    );
    SHORT.trial(s, low_data, &low, 1)?;
    let probe = LONG.bind(s, high_data, k, auth)?;
    let len = probe.command_pages();
    s.release(probe)?;

    let mut marked = vec![];
    for mark in MARKS.map(|m| m * MIB_PAGES) {
        if mark + 4 * len > total {
            break;
        }
        rows.fill(s, base, total - (mark - len / 2))?;
        for (i, data) in [low_data, high_data].into_iter().enumerate() {
            let first = next_page(s);
            let p = LONG.bind(s, data, k, auth)?;
            check_position(&p, base, first)?;
            let crosses = first < mark && first + len > mark;
            if p.command_pages() != len || crosses != (i == 0) || (i == 1 && first < mark) {
                return Err(format!("mark {mark} missed by page {first}").into());
            }
            println!("MARK page={mark} program={first}+{len}");
            marked.push((p, data));
        }
    }
    rows.fill(s, base, low.command_pages())?;
    let top_page = next_page(s);
    let top = SHORT.bind(s, high_data, k, auth)?;
    check_position(&top, base, top_page)?;
    let left = s.free_command_pages();
    if left > 1 {
        return Err(format!("{left} pages left unused").into());
    }

    // A full arena refuses more work and keeps its state.
    let before = (s.completions(), s.command_footprint());
    if rows.prepare(s, 1).is_ok()
        || s.stage_kernel(auth).is_ok()
        || (s.completions(), s.command_footprint()) != before
    {
        return Err("a full arena accepted more work".into());
    }

    SHORT.trial(s, high_data, &top, 3)?;
    for (i, (p, data)) in marked.iter().enumerate().rev() {
        LONG.trial(s, *data, p, 100 + i)?;
    }
    rows.run(s)?;
    SHORT.trial(s, low_data, &low, 30)?;
    for (i, (p, data)) in marked.iter().enumerate() {
        LONG.trial(s, *data, p, 200 + i)?;
        s.verify_program(p)?;
    }
    for p in rows.programs.iter().chain([&low, &top]) {
        s.verify_program(p)?;
    }

    // The top slot is reusable, and a reset returns every page.
    let slot = top.command_span();
    s.release(top)?;
    let again = SHORT.bind(s, low_data, k, auth)?;
    if again.command_span() != slot {
        return Err("top slot was not reused".into());
    }
    SHORT.trial(s, low_data, &again, 31)?;
    rows.check(s)?;
    s.reset_programs()?;
    if s.free_command_pages() != total || s.run(&again).is_ok() || s.run(&low).is_ok() {
        return Err("reset kept programs".into());
    }
    let last = SHORT.bind(s, high_data, k, auth)?;
    check_position(&last, base, 0)?;
    SHORT.trial(s, high_data, &last, 32)?;
    println!(
        "CHECKED mixed pages={} rows={} marked={} left={left} recovered={total}",
        total - left,
        rows.used,
        marked.len()
    );
    Ok(())
}

/// One program at each end of the arena that a session actually received.
fn ends(s: &mut DagSession) -> Result<()> {
    let total = s.total_command_pages();
    let mut rows = Rows::new(s, GROUP + 1)?;
    let first = rows.prepare(s, 1)?;
    let base = first.command_span().address();
    s.release(first)?;
    rows.fill(s, base, total - 2)?;
    rows.run(s)?;
    println!("CHECKED ends base={base:#x} pages={total}");
    Ok(())
}

pub fn offline() -> Result<()> {
    let [small, standard, wide] = offers()?;
    assert_eq!(standard.shared_bytes(), MAX_STOCK_SHARED_BYTES);
    assert_eq!(wide.shared_bytes(), MAX_STOCK_WIDE_SHARED_BYTES);
    assert_eq!(arena_bytes(224)?, MAX_STOCK_WIDE_SHARED_BYTES);
    for (free, plan) in [(2, small), (128, standard), (223, standard), (224, wide)] {
        assert_eq!(StockCommandPlan::select(&offers()?, free << 20)?, plan);
    }
    let rows = MAX_STOCK_WIDE_SHARED_BYTES as usize / PAGE / 2;
    let data = inputs(rows);
    let distinct: std::collections::BTreeSet<_> = data
        .chunks_exact(SLOT)
        .map(|r| r[GUARD..GUARD + 4].to_vec())
        .collect();
    assert_eq!(distinct.len(), rows);
    let bases = [0, 1, 2].map(|i| 0x1001_6000_0000_0000 + (i << 28));
    for first in (0..rows).step_by(GROUP) {
        products(first, GROUP.min(rows - first), bases)?;
    }
    println!("PASS arena inputs {rows} rows");
    Ok(())
}

pub fn main(args: &[String]) -> Result<()> {
    const USAGE: &str =
        "usage: dense_f32 arena add.bin MIB [--stock-sram] [--no-kernel | --planned | --choosing]";
    let [path, mib, flags @ ..] = args else {
        return Err(USAGE.into());
    };
    let (stock_sram, flags) = match flags {
        [first, rest @ ..] if first == "--stock-sram" => (true, rest),
        _ => (false, flags),
    };
    let mode = match flags {
        [] => "mixed",
        [f] if f == "--no-kernel" => "products",
        [f] if f == "--planned" => "planned",
        [f] if f == "--choosing" && !stock_sram => "choosing",
        _ => return Err(USAGE.into()),
    };
    let mut text = vec![];
    std::fs::File::open(path)?
        .take(KERNEL_BYTES + 1)
        .read_to_end(&mut text)?;
    let auth = chain::authenticate(&text)?;
    let mib: u64 = mib.parse()?;
    let shared_bytes = arena_bytes(mib)?;
    let config = DagConfig {
        hbm_bytes: HBM_BYTES,
        shared_bytes,
    }
    .validate_wide()?;
    let open = |config| {
        if stock_sram {
            DagSession::open_stock_sram(config)
        } else {
            DagSession::open(config)
        }
    };
    let sized = |shared_bytes| DagConfig {
        shared_bytes,
        ..config
    };
    if matches!(mode, "planned" | "choosing") && shared_bytes == MAX_STOCK_SHARED_BYTES {
        // Under a default override, a fixed wide request is refused without
        // opening the device. The offers below take the smaller pool.
        match open(sized(MAX_STOCK_WIDE_SHARED_BYTES)) {
            Err(e) if e.to_string().contains("-wide.json") => println!("REFUSED {e}"),
            Err(e) => return Err(e),
            Ok(_) => return Err("the default pool supplied a wide arena".into()),
        }
    }
    let mut s = match mode {
        "planned" if stock_sram => DagSession::open_stock_sram_planned(HBM_BYTES, &offers()?)?,
        "planned" => DagSession::open_planned(HBM_BYTES, &offers()?)?,
        "choosing" => {
            let sizes = [MAX_STOCK_WIDE_SHARED_BYTES, MAX_STOCK_SHARED_BYTES];
            let offers = sizes.map(|bytes| DagCandidate::from(sized(bytes)));
            let (s, chosen, free) = DagSession::open_choosing(&offers)?;
            println!("CHOSE candidate={chosen} hbm_shared={}", free.hbm_shared);
            s
        }
        _ => open(config)?,
    };
    let result = if s.shared_bytes() != shared_bytes {
        Err(format!("expected {shared_bytes} bytes, got {}", s.shared_bytes()).into())
    } else {
        match mode {
            "mixed" => exercise(&mut s, &auth),
            "products" => products_only(&mut s),
            _ => ends(&mut s),
        }
    };
    s.close()?;
    result?;
    println!("PASS arena mode={mode} mib={mib} stock_sram={stock_sram}");
    Ok(())
}
