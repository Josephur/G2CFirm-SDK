// SPDX-License-Identifier: MIT OR Apache-2.0
//! One windowed graph and two routed graphs over fixed offsets, so that
//! every owner runs the same products on the same bytes.
use g2cf_exec::{
    arena::{Arena, Span},
    packets::dag::{CompactTrain, Dag, Node, Operation},
    tpc::{Cache, IndexSpace, KERNEL_BYTES, Launch, Tensor},
};
use g2cf_mme_desc::{
    BLayout, Bf16Matrix, DenseF32Batch, Fp8Matrix, Fp32Gemm, Fp32Matrix, Gemm, Input,
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Unused bytes around each matrix, checked with the outputs.
const PAD: u64 = 4096;
pub const HBM: u64 = 160 << 20;
pub const SRAM: u64 = PANEL.0 * PANEL.1 * 2 + 2 * PAD;
/// Eight 128 × 128 FP32 matrices, rewritten by the windowed graph.
pub const SLOT: u64 = STACK;
pub const ROUTES: u64 = 4096;
const STACK: u64 = 8 * 128 * 128 * 4;
const PANEL: (u64, u64, u64) = (512, 1024, 9216);
const SLOTS: u64 = 16;
const ROWS: u64 = 8;
const EXPERTS: u64 = 4;
/// Products of two tiles each. More than 64 rows of K×N weights keep one
/// completion per tile, so together they exceed 128 credits.
const TAIL: u64 = 80;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Fill {
    Bf16,
    Fp8,
    F32,
    /// Written by the windowed graph.
    Window,
    /// Written by the routed graphs.
    Routed,
}

fn mix(mut v: u32) -> u32 {
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^ (v >> 16)
}

impl Fill {
    /// Finite inputs with every fraction bit in use. The accumulation order
    /// then shows in the results.
    pub fn bytes(self, len: u64, seed: u32) -> Vec<u8> {
        let word = |i: usize| mix(i as u32 ^ mix(seed));
        let len = len as usize;
        match self {
            Self::Bf16 => (0..len / 2)
                .flat_map(|i| {
                    let v = word(i);
                    (((v & 0x807f) | (122 + (v >> 16) % 10) << 7) as u16).to_le_bytes()
                })
                .collect(),
            Self::Fp8 => (0..len)
                .map(|i| {
                    let v = word(i);
                    ((v & 0x87) | (4 + (v >> 8) % 6) << 3) as u8
                })
                .collect(),
            Self::F32 => (0..len / 4)
                .flat_map(|i| {
                    let v = word(i);
                    ((v & 0x807f_ffff) | (122 + (v >> 23 & 7)) << 23).to_le_bytes()
                })
                .collect(),
            Self::Window | Self::Routed => {
                (0..len / 4).flat_map(|i| word(i).to_le_bytes()).collect()
            }
        }
    }
}

/// Matrix storage in order of allocation. `regions` holds offset, bytes
/// and content of each matrix in the HBM buffer, without its pads.
pub struct Work {
    hbm: Span,
    sram: Span,
    slot: Span,
    routes: Span,
    next: u64,
    pub regions: Vec<(u64, u64, Fill)>,
    /// Route words of both routed graphs, zero for each stock descriptor.
    pub words: Vec<u8>,
    /// Expected patched, skipped and passed descriptors per engine.
    pub counts: [[u32; 3]; 2],
}

fn node(op: Operation, after: &[usize]) -> Node {
    Node {
        op,
        after: after.to_vec(),
    }
}

fn bf(s: Span, columns: u64) -> Bf16Matrix {
    Bf16Matrix::new(s.address(), s.bytes(), columns as u32)
}

fn f32s(s: Span, columns: u64) -> Fp32Matrix {
    Fp32Matrix::new(s.address(), s.bytes(), columns as u32)
}

fn fp8(s: Span, columns: u64) -> Fp8Matrix {
    Fp8Matrix::new(s.address(), s.bytes(), columns as u32, 7)
}

const NO_LOOP: &str = "the product has no such row mapping";

impl Work {
    pub fn new(hbm: Span, sram: Span, slot: Span, routes: Span) -> Self {
        Self {
            hbm,
            sram,
            slot,
            routes,
            next: 0,
            regions: vec![],
            words: vec![0; ROUTES as usize],
            counts: [[0; 3]; 2],
        }
    }

    fn take(&mut self, bytes: u64, fill: Fill) -> Result<Span> {
        let at = self.next + PAD;
        self.next = (at + bytes + PAD).next_multiple_of(PAD);
        self.regions.push((at, bytes, fill));
        Ok(self.hbm.subspan(at, bytes)?)
    }

    /// The bytes from `region` through its pads, relative to the buffer.
    pub fn padded(&(at, bytes, _): &(u64, u64, Fill)) -> (u64, u64) {
        (at - PAD, bytes + 2 * PAD)
    }

    /// Dense FP32 batches through a reused slot and an update in place, row
    /// loops, split loops, a panel whose A a kernel writes to SRAM, long
    /// columns and a tail that needs more than one window.
    pub fn windowed(
        &mut self,
        kernel: impl Fn([Span; 2], u32) -> Result<Launch>,
    ) -> Result<Vec<Node>> {
        use Fill::{Bf16, F32, Fp8, Window};
        let slot = self.slot;
        let mut nodes = vec![];

        let a = self.take(STACK, F32)?;
        let b = self.take(STACK, F32)?;
        let x = self.take(STACK, Window)?;
        let y = self.take(STACK, Window)?;
        let batch = |from, to| {
            let [from, by, to] = [from, b, to].map(|s| f32s(s, 128));
            DenseF32Batch::new(8, [128; 3], BLayout::Kn, from, by, to)
        };
        nodes.push(node(Operation::DenseF32(batch(a, slot)?), &[]));
        nodes.push(node(Operation::DenseF32(batch(slot, x)?), &[]));
        // Nothing infers this edge: the slot is free after its last reader.
        nodes.push(node(Operation::DenseF32(batch(x, slot)?), &[1]));
        nodes.push(node(Operation::DenseF32(batch(slot, y)?), &[]));
        let update = batch(a, y)?.add_to_output()?;
        nodes.push(node(Operation::DenseF32(update), &[]));

        let (m, k, n) = (4096, 256, 512);
        let a = self.take(m * k * 2, Bf16)?;
        let b = self.take(n * k * 2, Bf16)?;
        let c = self.take(m * n * 4, Window)?;
        let [dm, dk, dn] = [m, k, n].map(|v| v as u32);
        let g = Fp32Gemm::new(dm, dk, dn, BLayout::Nk, bf(a, k), bf(b, k), f32s(c, n))?;
        let g = g.with_row_loop().ok_or(NO_LOOP)?;
        nodes.push(node(Operation::Fp32(g), &[]));

        let (m, k, n) = (2048, 512, 1024);
        let a = self.take(m * k * 2, Bf16)?;
        let b = self.take(n * k * 2, Bf16)?;
        let c = self.take(m * n * 2, Window)?;
        let [dm, dk, dn] = [m, k, n].map(|v| v as u32);
        let g = Gemm::bf16_nk(dm, dk, dn, bf(a, k), bf(b, k), bf(c, n))?;
        let g = g.with_row_loop().ok_or(NO_LOOP)?;
        nodes.push(node(Operation::Gemm(g), &[]));

        let (m, k, n) = (1024, 4096, 256);
        let a = self.take(m * k, Fp8)?;
        let b = self.take(n * k, Fp8)?;
        let c = self.take(m * n * 4, Window)?;
        let [dm, dk, dn] = [m, k, n].map(|v| v as u32);
        let g = Fp32Gemm::fp8_143(dm, dk, dn, BLayout::Kn, fp8(a, k), fp8(b, n), f32s(c, n))?;
        let g = g.with_split_loop(true).ok_or(NO_LOOP)?;
        nodes.push(node(Operation::Fp32(g), &[]));

        let (m, k, n) = (4096, 1024, 128);
        let a = self.take(m * k * 2, Bf16)?;
        let b = self.take(n * k * 2, Bf16)?;
        let c = self.take(m * n * 4, Window)?;
        let [dm, dk, dn] = [m, k, n].map(|v| v as u32);
        let g = Fp32Gemm::new(dm, dk, dn, BLayout::Kn, bf(a, k), bf(b, n), f32s(c, n))?;
        let g = g.with_split_loop(false).ok_or(NO_LOOP)?;
        nodes.push(node(Operation::Fp32(g), &[]));

        let (m, k, n) = PANEL;
        let source = self.take(m * k * 2, Bf16)?;
        let a = self.sram.subspan(PAD, m * k * 2)?;
        let b = self.take(n * k * 2, Bf16)?;
        let c = self.take(m * n * 2, Window)?;
        nodes.push(node(Operation::Tpc(kernel([source, a], 0x3f80)?), &[]));
        let [dm, dk, dn] = [m, k, n].map(|v| v as u32);
        let g = Gemm::bf16_panel_nk(dm, dk, dn, bf(a, k), bf(b, k), bf(c, n))?;
        let g = g.with_panel_walk(512, dn, false).ok_or(NO_LOOP)?;
        nodes.push(node(Operation::Gemm(g), &[]));

        let (m, k, n) = (16, 256, 32768);
        let a = self.take(m * k * 2, Bf16)?;
        let b = self.take(n * k * 2, Bf16)?;
        let c = self.take(m * n * 2, Window)?;
        let y = self.take(m * n * 2, Window)?;
        let [dm, dk, dn] = [m, k, n].map(|v| v as u32);
        let g = Gemm::bf16_long_nk(dm, dk, dn, bf(a, k), bf(b, k), bf(c, n))?;
        let g = g.with_repeated_nk(8192).ok_or(NO_LOOP)?;
        nodes.push(node(Operation::Gemm(g), &[]));
        nodes.push(node(Operation::Tpc(kernel([c, y], 0xbf00)?), &[]));

        let (m, k, n) = (128, 128, 128);
        let a = self.take(TAIL * m * k * 2, Bf16)?;
        let b = self.take(k * n * 2, Bf16)?;
        let c = self.take(TAIL * m * n * 2, Window)?;
        for i in 0..TAIL {
            let a = bf(a.subspan(i * m * k * 2, m * k * 2)?, k);
            let c = bf(c.subspan(i * m * n * 2, m * n * 2)?, n);
            let g = Gemm::bf16(m as u32, k as u32, n as u32, a, bf(b, n), c)?;
            nodes.push(node(Operation::Gemm(g), &[]));
        }
        Ok(nodes)
    }

    fn train(&mut self, [k, n]: [u64; 2], input: Input, first: u64) -> Result<(Operation, Span)> {
        let wide = u64::from(input.bytes());
        let fill = if wide == 1 { Fill::Fp8 } else { Fill::Bf16 };
        let rows = SLOTS * ROWS;
        let a = self.take(rows * k * wide, fill)?;
        let bank = k * n * wide;
        let b = self.take(EXPERTS * bank, fill)?;
        let c = self.take(rows * n * 2, Fill::Routed)?;
        // Full, partial and empty slots.
        for slot in 0..SLOTS {
            let live = [ROWS, 3, 0, ROWS, 1][slot as usize % 5];
            let word = if live == 0 {
                0
            } else {
                (live << 16) | ((slot * 7 + 1) % EXPERTS)
            };
            let at = 4 * (first + slot) as usize;
            self.words[at..at + 4].copy_from_slice(&(word as u32).to_le_bytes());
        }
        let train = CompactTrain::new(
            k as u32,
            n as u32,
            ROWS as u32,
            SLOTS as u32,
            &[(SLOTS as u32, input)],
            a,
            b,
            EXPERTS as u32,
            bank as u32,
            c,
            self.routes.subspan(4 * first, 4 * SLOTS)?,
        )?;
        Ok((Operation::CompactMme(train), c))
    }

    /// A BF16 train, a stock product of its output and an FP8 train, then a
    /// graph of one train, which restarts the firmware cursor by itself.
    pub fn routed(&mut self) -> Result<[Vec<Node>; 2]> {
        let (first, c) = self.train([512, 1024], Input::Bf16, 0)?;
        let b = self.take(1024 * 512 * 2, Fill::Bf16)?;
        let x = self.take(64 * 512 * 2, Fill::Routed)?;
        let [a, b, x] = [c, b, x].map(|s| s.address());
        let stock = Gemm::contiguous(64, 1024, 512, Input::Bf16, a, b, x)?;
        let passed = stock.tile_count();
        let bias = Input::Fp8_143 {
            bias_a: 7,
            bias_b: 7,
        };
        let (second, _) = self.train([1024, 512], bias, SLOTS + u64::from(passed))?;
        let (single, _) = self.train([512, 512], Input::Bf16, 256)?;
        let live = |first: usize| {
            let words = self.words[4 * first..].chunks_exact(4);
            words.take(SLOTS as usize).filter(|w| **w != [0; 4]).count() as u32
        };
        let slots = SLOTS as u32;
        let both = live(0) + live(SLOTS as usize + passed as usize);
        self.counts = [
            [both, 2 * slots - both, passed],
            [live(256), slots - live(256), 0],
        ];
        Ok([
            vec![
                node(first, &[]),
                node(Operation::Gemm(stock), &[0]),
                node(second, &[1]),
            ],
            vec![node(single, &[])],
        ])
    }

    /// One short windowed product on the inputs of the first graph.
    pub fn short(&self) -> Result<Vec<Node>> {
        let view = |i: usize| -> Result<Fp32Matrix> {
            let (at, bytes, _) = self.regions[i];
            Ok(f32s(self.hbm.subspan(at, bytes)?, 128))
        };
        let g = DenseF32Batch::new(8, [128; 3], BLayout::Kn, view(0)?, view(1)?, view(2)?)?;
        Ok(vec![node(Operation::DenseF32(g), &[])])
    }
}

/// MME work descriptors per engine of a graph without trains.
pub fn descriptors(nodes: &[Node]) -> u32 {
    let tiles = |n: &Node| match &n.op {
        Operation::Gemm(g) => g.tile_count(),
        Operation::Fp32(g) => g.tile_count(),
        Operation::DenseF32(g) => g.tile_count(),
        _ => 0,
    };
    nodes.iter().map(tiles).sum()
}

/// Rows of 128 BF16 values, on as many TPCs as one round allows.
pub fn space(bytes: u64) -> IndexSpace {
    let rows = (bytes / 256) as u32;
    IndexSpace {
        base: [0; 5],
        grid: [1, rows, 1, 1, 1],
        box_size: [1, rows.div_ceil(24), 1, 1, 1],
        first_tpc: 0,
    }
}

pub fn tensors(views: [Span; 2]) -> Result<[Tensor; 2]> {
    let rows = (views[0].bytes() / 256) as u32;
    Ok([
        Tensor::dense(views[0], &[128, rows])?,
        Tensor::dense(views[1], &[128, rows])?,
    ])
}

/// The BF16 add of the native emitter. Needs no vendor compiler.
pub const ADD: g2cf_exec::tpc::native::Plan = g2cf_exec::tpc::native::Plan {
    kernel: g2cf_exec::tpc::native::Pointwise::Bf16Add,
    unroll: 1,
};

/// Build every graph on placeholder addresses.
pub fn offline() -> Result<()> {
    let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 256 << 20)?;
    let code = hbm.persistent(KERNEL_BYTES, KERNEL_BYTES)?;
    let [data, slot] = [HBM, SLOT].map(|v| hbm.persistent(v, PAD));
    let (data, slot) = (data?, slot?);
    let routes = hbm.persistent(ROUTES, PAD)?;
    let sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?.persistent(SRAM, PAD)?;
    let text = ADD.emit()?;
    let auth = ADD.authenticate(g2cf_exec::kernel::Kernel::binary(&text)?)?;
    let mut work = Work::new(data, sram, slot, routes);
    let nodes = work.windowed(|views, bias| {
        let owned = [data, sram, code];
        let views_len = views[0].bytes();
        Ok(auth.launch(
            &owned,
            code,
            &tensors(views)?,
            &[bias],
            space(views_len),
            Cache::Prefetch,
        )?)
    })?;
    let nodes = Dag::with_tiled_reuse(nodes, &[data, sram, slot, routes], &[slot])?;
    let pages = Dag::tiled_window_pages(&nodes, &[slot], 128)?;
    let [routed, single] = work.routed()?;
    // The windowed policy refuses a train.
    if Dag::tiled_window_pages(&single, &[], 128).is_ok() || routed.len() != 3 {
        return Err("unexpected routed graph".into());
    }
    println!(
        "PASS offline, {} windowed nodes, {} descriptors, {pages} pages, {} MiB of data",
        nodes.len(),
        descriptors(&nodes),
        work.next >> 20
    );
    Ok(())
}
