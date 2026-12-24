// SPDX-License-Identifier: MIT OR Apache-2.0
//! Host time to infer the edges of a large tiled graph and to compile it,
//! with a digest of both results. Opens no device.
use g2cf_exec::{
    arena::{Arena, Span},
    kernel::Kernel,
    packets::{
        SyncPool,
        dag::{Dag, Node, Operation},
    },
    tpc::{
        Authenticated, Cache, IndexSpace, KERNEL_BYTES, Tensor,
        native::{Plan, Pointwise},
    },
};
use g2cf_mme_desc::{Bf16Matrix, Gemm};
use g2cf_proto::crypto::sha384;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const HBM: u64 = 0x1001_6000_5000_0000;
const SYNC_MANAGER: u64 = 0x1000_007f_fc50_0000;
/// Bytes of one 64 × 64 BF16 matrix.
const SLOT: u64 = 8192;
/// Slots that a ring graph rewrites in turn.
const RING: usize = 256;
/// Slots that the caller filled before the graph.
const OLD: usize = 64;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (nodes, rounds) = match args.as_slice() {
        [] => (3000, 9),
        [n, r] => (n.parse()?, r.parse()?),
        _ => return Err("usage: prepare_time [NODES ROUNDS]".into()),
    };
    println!("graph,nodes,edges,infer_ms,compile_ms,pages_ms,digest");
    for ring in [false, true] {
        run(nodes, rounds, ring)?;
    }
    Ok(())
}

struct Graph<'a> {
    data: Span,
    weights: Span,
    code: Span,
    add: &'a Authenticated<'a>,
    wide: bool,
}

impl Graph<'_> {
    fn slots(&self, first: usize, count: u64) -> Result<Span> {
        Ok(self.data.subspan(first as u64 * SLOT, count * SLOT)?)
    }

    /// Two products and an add in turn. Each reads results of up to 64 nodes
    /// earlier. Every ninth product reads four neighboring results at once.
    fn node(&self, i: usize, slot: impl Fn(usize) -> usize, seed: &mut u64) -> Result<Operation> {
        let mut back = |most: usize| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            slot(i + OLD - 1 - (*seed >> 33) as usize % most)
        };
        let out = self.slots(slot(i + OLD), 1)?;
        if i % 3 == 2 {
            let views = [self.slots(back(8), 1)?, self.slots(back(64), 1)?, out];
            let [a, _, c] = views.map(|v| Tensor::dense(v, &[128, 32]));
            let space = IndexSpace {
                base: [0; 5],
                grid: [1, 32, 1, 1, 1],
                box_size: [1, 2, 1, 1, 1],
                first_tpc: 0,
            };
            let owned = [self.data, self.code];
            return Ok(Operation::Tpc(self.add.launch(
                &owned,
                self.code,
                &[a?, c?],
                &[0],
                space,
                Cache::Prefetch,
            )?));
        }
        let first = back(64);
        let wide = self.wide && i.is_multiple_of(9) && first >= 4;
        let (a, k) = if wide {
            (self.slots(first - 4, 4)?, 256)
        } else {
            (self.slots(first, 1)?, 64)
        };
        let b = self.weights.subspan((i as u64 % 64) * 4 * SLOT, 4 * SLOT)?;
        let [a, b, c] = [(a, k), (b, 64), (out, 64)]
            .map(|(s, stride)| Bf16Matrix::new(s.address(), s.bytes(), stride));
        Ok(Operation::Gemm(Gemm::bf16(64, k, 64, a, b, c)?))
    }
}

fn median(mut times: Vec<Duration>) -> f64 {
    times.sort_unstable();
    times[times.len() / 2].as_secs_f64() * 1e3
}

fn run(count: usize, rounds: usize, ring: bool) -> Result<()> {
    let slots = if ring { RING } else { count + OLD };
    let mut hbm = Arena::hbm(HBM, 1 << 30)?;
    let commands = hbm.persistent(256 << 20, 4096)?;
    let code = hbm.persistent(KERNEL_BYTES, KERNEL_BYTES)?;
    let data = hbm.persistent(slots as u64 * SLOT, SLOT)?;
    let weights = hbm.persistent(256 * SLOT, SLOT)?;
    let plan = Plan {
        kernel: Pointwise::Bf16Add,
        unroll: 1,
    };
    let text = plan.emit()?;
    let add = plan.authenticate(Kernel::binary(&text)?)?;
    let graph = Graph {
        data,
        weights,
        code,
        add: &add,
        // A rewrite must cover each earlier view of its bytes.
        wide: !ring,
    };
    let mut seed = 0x2545_f491_4f6c_dd1d;
    let nodes = (0..count)
        .map(|i| {
            Ok(Node {
                op: graph.node(i, |n| n % slots, &mut seed)?,
                // A rewrite needs explicit edges from all earlier users.
                after: if ring {
                    i.checked_sub(1).into_iter().collect()
                } else {
                    vec![]
                },
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let buffers = [data, weights];
    let reuse = if ring { &buffers[..1] } else { &[] };
    let pool = SyncPool::new(SYNC_MANAGER, 512, 8, 640, 24)?;
    let mut times = [vec![], vec![], vec![]];
    let mut last = None;
    for _ in 0..rounds {
        let input = nodes.clone();
        let start = Instant::now();
        let bound = Dag::with_tiled_reuse(input, &buffers, reuse)?;
        times[0].push(start.elapsed());
        let mut bytes = Vec::new();
        for node in &bound {
            bytes.extend((node.after.len() as u32).to_le_bytes());
            bytes.extend(node.after.iter().flat_map(|&p| (p as u32).to_le_bytes()));
        }
        // Only the windowed policy takes ordered rewrites.
        if !ring {
            let start = Instant::now();
            let dag =
                Dag::new_tiled_mixed_pipeline(&bound, &buffers, commands, &[(code, &add)], &pool)?;
            times[1].push(start.elapsed());
            bytes.extend(dag.image().1);
        }
        let start = Instant::now();
        let pages = Dag::tiled_window_pages(&bound, reuse, 128)?;
        times[2].push(start.elapsed());
        bytes.extend(pages.to_le_bytes());
        let edges: usize = bound.iter().map(|n| n.after.len()).sum();
        let result = (edges, sha384(&bytes));
        if last.is_some_and(|l| l != result) {
            return Err("two rounds differ".into());
        }
        last = Some(result);
    }
    let (edges, digest) = last.ok_or("no rounds")?;
    let digest: String = digest[..8].iter().map(|b| format!("{b:02x}")).collect();
    let [infer, compile, pages] = times;
    let compile = if ring {
        "-".into()
    } else {
        format!("{:.2}", median(compile))
    };
    println!(
        "{},{count},{edges},{:.2},{compile},{:.2},{digest}",
        if ring { "ring" } else { "free" },
        median(infer),
        median(pages)
    );
    Ok(())
}
