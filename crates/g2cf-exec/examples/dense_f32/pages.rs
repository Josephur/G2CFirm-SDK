// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline page counts against the pages a stock session keeps, then
//! placement in a used arena. Every result is checked after each run.
use super::{
    chain::Chain,
    panels::{PAD, Result},
};
use g2cf_exec::{
    arena::{Arena, Span},
    packets::{
        PacketError,
        dag::{Dag, Node, Operation},
    },
    runtime::dag::{DagConfig, DagSession, PreparedDag, ResidentBuffer, StagedKernel},
    tpc::Authenticated,
};
use g2cf_mme_desc::{Gemm, Input};

/// Compute completion depth of the stock SCAL configuration.
const DEPTH: u32 = 128;
const M: usize = 64;
const K: usize = 2048;
const ROW: usize = M * K * 2;

/// Small, crossing the 64-descriptor list limit, and many matrices.
const CHAINS: [Chain; 4] = [
    chain(128, 5, 4),
    chain(64, 1, 65),
    chain(64, 48, 4),
    chain(64, 9, 65),
];
/// Tiled BF16 products per program. All but the first read their
/// predecessor's result, or the original input if `false`.
const PRODUCTS: [(usize, bool); 4] = [(1, true), (12, true), (40, false), (48, true)];

const fn chain(width: usize, count: usize, depth: usize) -> Chain {
    Chain {
        width,
        count,
        depth,
    }
}

/// `count` products of 64×2048 with a shared identity matrix.
fn products(buf: Span, count: usize, linked: bool) -> Result<Vec<Node>> {
    let at = |i: usize| buf.address() + (i * ROW) as u64;
    let identity = at(PRODUCTS.map(|p| p.0).into_iter().max().unwrap() + 1);
    let nodes = (0..count)
        .map(|i| {
            let a = at(if linked { i } else { 0 });
            let [m, k] = [M as u32, K as u32];
            let g = Gemm::contiguous(m, k, k, Input::Bf16, a, identity, at(i + 1))?;
            if g.tile_count() < 2 {
                return Err("expected a tiled product".into());
            }
            Ok(Node {
                op: Operation::Gemm(g),
                after: vec![],
            })
        })
        .collect::<Result<_>>()?;
    Ok(Dag::with_tiled_dependencies(nodes, &[buf])?)
}

fn product_space() -> u64 {
    let slots = PRODUCTS.map(|p| p.0).into_iter().max().unwrap() + 1;
    (slots * ROW + K * K * 2) as u64
}

/// Pages of every program, chains first, from placeholder addresses alone.
fn counts(auth: &Authenticated<'_>) -> Result<Vec<usize>> {
    let count = |name: String, nodes: Vec<Node>| -> Result<usize> {
        let pages = Dag::tiled_window_pages(&nodes, &[], DEPTH)?;
        let bound = Dag::command_pages_upper_bound(&nodes)?;
        println!(
            "COUNT {name} nodes={} pages={pages} bound={bound}",
            nodes.len()
        );
        Ok(pages)
    };
    let mut out = vec![];
    for c in CHAINS {
        let name = format!("chain-{}x{}x{}", c.width, c.count, c.depth);
        out.push(count(name, c.offline_nodes(auth)?)?);
    }
    let buf = Arena::hbm(0x1001_6000_8000_0000, product_space())?.backing();
    for (n, linked) in PRODUCTS {
        let name = format!("products-{n}-{}", if linked { "linked" } else { "free" });
        out.push(count(name, products(buf, n, linked)?)?);
    }
    Ok(out)
}

pub fn offline(auth: &Authenticated<'_>) -> Result<()> {
    counts(auth).map(|_| ())
}

struct Bench<'a> {
    s: &'a mut DagSession,
    auth: &'a Authenticated<'a>,
    kernel: StagedKernel,
    chain_data: ResidentBuffer,
    product_data: ResidentBuffer,
    input: Vec<u8>,
    runs: usize,
}

impl Bench<'_> {
    fn prepare(&mut self, i: usize) -> Result<PreparedDag> {
        let Some(j) = i.checked_sub(CHAINS.len()) else {
            return CHAINS[i].bind(self.s, self.chain_data, self.kernel, self.auth);
        };
        let (n, linked) = PRODUCTS[j];
        let nodes = products(self.product_data.span(), n, linked)?;
        let p = self.s.prepare_tiled_windows(|_| Ok(nodes))?;
        self.s.verify_program(&p)?;
        Ok(p)
    }

    /// Poison all results, run once and compare every result byte.
    fn run(&mut self, i: usize, p: &PreparedDag) -> Result<()> {
        self.runs += 1;
        let Some(j) = i.checked_sub(CHAINS.len()) else {
            return CHAINS[i].trial(self.s, self.chain_data, p, self.runs);
        };
        // A product with the identity repeats the input.
        let n = PRODUCTS[j].0;
        let (at, bytes) = (ROW as u64, n * ROW);
        self.s
            .upload_range(self.product_data, at, &vec![0x5a; bytes])?;
        let r = self.s.run(p)?;
        if r.compute_increments != p.increments() || r.sobs[..2] != p.counters() {
            return Err("product completion mismatch".into());
        }
        let got = self.s.download_range(self.product_data, at, bytes as u64)?;
        if got.chunks_exact(ROW).any(|c| c != self.input) {
            return Err(format!("wrong product in a program of {n}").into());
        }
        Ok(())
    }
}

fn no_space(e: &(dyn std::error::Error + 'static)) -> bool {
    e.downcast_ref::<PacketError>() == Some(&PacketError::CommandSpace)
}

fn exercise(b: &mut Bench<'_>, counts: &[usize]) -> Result<()> {
    let total = b.s.total_command_pages();

    // Every count against the live footprint, with all programs resident.
    let mut live = vec![];
    for (i, &count) in counts.iter().enumerate() {
        let before = b.s.command_footprint().command_pages;
        let p = b.prepare(i)?;
        let kept = b.s.command_footprint().command_pages - before;
        println!(
            "KEPT program={i} offline={count} handle={} footprint={kept}",
            p.command_pages()
        );
        if p.command_pages() != count || kept != count {
            return Err(format!("program {i} differs from its count").into());
        }
        b.run(i, &p)?;
        live.push(p);
    }
    let sum: usize = counts.iter().sum();
    if b.s.command_footprint().command_pages != sum {
        return Err("the counts do not add up".into());
    }
    println!("CHECKED footprint pages={sum} programs={}", live.len());

    // Fill the arena with the largest list of products.
    let big = counts.len() - 1;
    let mut fill = vec![];
    let error = loop {
        match b.prepare(big) {
            Ok(p) => fill.push(p),
            Err(e) => break e,
        }
    };
    if !no_space(&*error) || fill.len() < 3 {
        return Err(format!("unexpected end of the arena: {error}").into());
    }
    let tail = b.s.free_command_pages();

    // Open three separate holes with enough pages in total. The refusal
    // leaves everything in place.
    let holes = [0, 2, CHAINS.len() + 1];
    let mut slots = vec![];
    for i in holes.into_iter().rev() {
        let p = live.remove(i);
        slots.push(p.command_span());
        b.s.release(p)?;
    }
    slots.reverse();
    let free = b.s.free_command_pages();
    let state = (b.s.completions(), b.s.command_footprint());
    let error = b.prepare(big).err().ok_or("no contiguous run was free")?;
    if !no_space(&*error)
        || free < counts[big]
        || (b.s.completions(), b.s.command_footprint()) != state
    {
        return Err(format!("unexpected refusal with {free} pages: {error}").into());
    }
    println!("REFUSED need={} free={free} tail={tail}", counts[big]);

    // Each small program returns to the hole that fits it, although its
    // bound is longer, and computes from there.
    for (i, slot) in holes.into_iter().zip(slots) {
        let p = b.prepare(i)?;
        if p.command_span() != slot {
            return Err(format!("program {i} skipped the hole that fits it").into());
        }
        b.run(i, &p)?;
        live.insert(i, p);
    }
    // One long release admits the refused program.
    let hole = fill.remove(1);
    let slot = hole.command_span();
    b.s.release(hole)?;
    let p = b.prepare(big)?;
    if p.command_span() != slot || b.s.free_command_pages() != tail {
        return Err("the released run was not reused".into());
    }
    b.run(big, &p)?;
    fill.push(p);

    for (i, p) in live.iter().enumerate() {
        b.s.verify_program(p)?;
        b.run(i, p)?;
    }
    for p in &fill {
        b.s.verify_program(p)?;
        b.run(big, p)?;
    }
    for p in fill.into_iter().chain(live) {
        b.s.release(p)?;
    }
    if b.s.free_command_pages() != total {
        return Err("pages were not returned".into());
    }
    println!("CHECKED placement runs={} recovered={total}", b.runs);
    Ok(())
}

pub fn main(auth: &Authenticated<'_>) -> Result<()> {
    // Before the card is opened.
    let counts = counts(auth)?;
    let mut s = DagSession::open(DagConfig {
        hbm_bytes: 128 << 20,
        shared_bytes: 1 << 20,
    })?;
    let result = (|| {
        println!("DEPTH {}", s.completion_depth());
        if s.completion_depth() != DEPTH {
            return Err("unexpected completion depth".into());
        }
        let kernel = s.stage_kernel(auth)?;
        let space = CHAINS.map(Chain::space).into_iter().max().unwrap();
        let chain_data = s.alloc_hbm_aligned(space, PAD as u64)?;
        let product_data = s.alloc_hbm_aligned(product_space(), PAD as u64)?;
        let input: Vec<u8> = (0..M * K)
            .flat_map(|i| {
                let v = ((i * 173 + 9) % 251) as f32 - 125.0;
                <[u8; 2]>::try_from(&v.to_le_bytes()[2..]).unwrap()
            })
            .collect();
        s.upload_range(product_data, 0, &input)?;
        let mut identity = vec![0; K * K * 2];
        for i in 0..K {
            let at = i * (K + 1) * 2;
            identity[at..at + 2].copy_from_slice(&[0x80, 0x3f]);
        }
        s.upload_range(
            product_data,
            product_space() - identity.len() as u64,
            &identity,
        )?;
        let mut bench = Bench {
            s: &mut s,
            auth,
            kernel,
            chain_data,
            product_data,
            input,
            runs: 0,
        };
        exercise(&mut bench, &counts)
    })();
    s.close()?;
    result?;
    println!("PASS FP32 mode=pages");
    Ok(())
}
