// SPDX-License-Identifier: MIT OR Apache-2.0
use g2cf_exec::{
    arena::Span,
    kernel::Kernel,
    packets::{
        PacketError,
        dag::{CompactTrain, Node, Operation},
    },
    runtime::dag::{DagBinder, DagConfig, DagSession, PreparedDag, ResidentBuffer, StagedKernel},
    tpc::{Authenticated, Cache, Element, IndexSpace, KERNEL_BYTES, KernelSpec, Operand, Tensor},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp8Matrix, Fp32Gemm, Fp32Matrix};
use std::io::Read;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const PAD: usize = 4096;
/// Largest stack that one launch of the reader takes, in FP32 words.
const STACK: usize = 128 * 128 * 256;

/// `crates/g2cf-exec/tpc/fp32-add.c`, as in the `dense_f32` example.
const ADD: KernelSpec<'static> = KernelSpec {
    text_sha384: [
        0xd9, 0x95, 0x67, 0xad, 0xb8, 0xa1, 0x0a, 0xa5, 0x4f, 0x35, 0xfa, 0xa1, 0x6a, 0xb2, 0x64,
        0xfa, 0x21, 0xd8, 0x07, 0xf5, 0x2e, 0x8d, 0x0a, 0x30, 0xf6, 0xb8, 0xaf, 0xa9, 0x3f, 0xf5,
        0xd3, 0x94, 0xec, 0xcd, 0xb0, 0xbf, 0xa5, 0xbc, 0x83, 0xe6, 0x1c, 0x4f, 0xfb, 0xa3, 0x68,
        0x26, 0x14, 0xd1,
    ],
    operands: &[
        Operand::Input(Element::F32),
        Operand::Input(Element::F32),
        Operand::Output(Element::F32),
    ],
    scalar_words: 0,
    validate: |t, s, g| {
        let batch = g.grid[2];
        if t.len() != 3
            || !s.is_empty()
            || g.base != [0; 5]
            || g.grid != [2, 128, batch, 1, 1]
            || !(1..=256).contains(&batch)
        {
            return Err(PacketError::Job);
        }
        for x in t {
            if *x != Tensor::dense(x.buffer, &[128, 128, batch])? {
                return Err(PacketError::Job);
            }
        }
        Ok(())
    },
};

#[derive(Clone, Copy, Debug)]
enum Cut {
    Plain,
    Block(u32),
    Split,
}

#[derive(Clone, Copy, Debug)]
struct Case {
    dims: [usize; 3],
    layout: BLayout,
    cut: Cut,
    fp8: bool,
    /// Extra elements in each row of A, B and C.
    gap: usize,
    products: usize,
    tiles: u32,
}

fn cases() -> Vec<Case> {
    use BLayout::{Kn, Nk};
    let mut out = vec![];
    for (dims, layout, cut, gap, products, tiles) in [
        ([1024, 512, 1024], Nk, Cut::Block(128), 0, 4, 8),
        ([2048, 1024, 256], Kn, Cut::Split, 0, 4, 4),
        // Column tiles, dense and with gaps and partial last columns.
        ([128, 512, 8192], Kn, Cut::Plain, 0, 4, 4),
        ([128, 2048, 4096], Kn, Cut::Plain, 0, 4, 8),
        ([128, 2048, 4096], Nk, Cut::Plain, 0, 4, 8),
        ([96, 256, 5000], Kn, Cut::Plain, 64, 4, 10),
        // More than one list.
        ([256, 128, 73728], Nk, Cut::Plain, 0, 1, 72),
        ([64, 128, 98304], Kn, Cut::Plain, 64, 1, 96),
    ] {
        for fp8 in [false, true] {
            if !(fp8 && matches!(cut, Cut::Block(_))) {
                out.push(Case {
                    dims,
                    layout,
                    cut,
                    fp8,
                    gap,
                    products,
                    tiles,
                });
            }
        }
    }
    out
}

fn mix(mut v: u32) -> u32 {
    v = v.wrapping_add(0x9e37_79b9);
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^ (v >> 16)
}

fn noise(bytes: usize, seed: u32) -> Vec<u8> {
    let seed = mix(seed);
    let words = (0..bytes.div_ceil(4)).flat_map(|i| mix(i as u32 ^ seed).to_le_bytes());
    words.take(bytes).collect()
}

/// Finite values with every fraction bit in use, so that a result depends
/// on the order of the accumulation.
fn operand(len: usize, seed: u32, fp8: bool) -> Vec<u8> {
    let seed = mix(seed);
    let mut out = Vec::with_capacity(2 * len);
    for i in 0..len {
        let v = mix(i as u32 ^ seed);
        if fp8 {
            out.push(((v & 0x87) | ((4 + (v >> 8) % 6) << 3)) as u8);
        } else {
            out.extend((((v & 0x807f) | ((122 + (v >> 16) % 10) << 7)) as u16).to_le_bytes());
        }
    }
    out
}

fn floats(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    let words = bytes.chunks_exact(4);
    words.map(|v| f32::from_le_bytes(v.try_into().unwrap()))
}

fn same(got: &[u8], want: &[u8], label: &str) -> Result<()> {
    if got == want {
        return Ok(());
    }
    let bad = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let at = got.iter().zip(want).position(|(a, b)| a != b);
    Err(format!("{label}: {bad} bytes differ, first {at:?}").into())
}

impl Case {
    fn pitches(self) -> [usize; 3] {
        let [_, k, n] = self.dims;
        let b = if self.layout == BLayout::Nk { k } else { n };
        [k, b, n].map(|v| v + self.gap)
    }

    /// Elements of A, B and C with all gaps between rows.
    fn elements(self) -> [usize; 3] {
        let [m, k, n] = self.dims;
        let [lda, ldb, ldc] = self.pitches();
        let rows = if self.layout == BLayout::Nk { n } else { k };
        [m * lda, rows * ldb, m * ldc]
    }

    fn c_bytes(self) -> usize {
        4 * self.elements()[2]
    }

    fn plan(self, [a, b, c]: [u64; 3]) -> Result<Fp32Gemm> {
        let [m, k, n] = self.dims.map(|v| v as u32);
        let [lda, ldb, ldc] = self.pitches().map(|v| v as u32);
        let [sa, sb, sc] = self.elements().map(|v| v as u64);
        let c = Fp32Matrix::new(c, 4 * sc, ldc);
        let g = if self.fp8 {
            let (a, b) = (Fp8Matrix::new(a, sa, lda, 7), Fp8Matrix::new(b, sb, ldb, 7));
            Fp32Gemm::fp8_143(m, k, n, self.layout, a, b, c)?
        } else {
            let a = Bf16Matrix::new(a, 2 * sa, lda);
            Fp32Gemm::new(m, k, n, self.layout, a, Bf16Matrix::new(b, 2 * sb, ldb), c)?
        };
        let g = match self.cut {
            Cut::Plain => Some(g),
            Cut::Block(rows) => g.with_row_block(rows),
            Cut::Split => g.with_split_rows(),
        }
        .ok_or("unsupported cut")?;
        if g.tile_count() != self.tiles {
            return Err(format!("{self:?} has {} tiles", g.tile_count()).into());
        }
        Ok(g)
    }

    /// Guards of [PAD] bytes on both sides.
    fn slot(self) -> usize {
        self.c_bytes() + 2 * PAD
    }
}

pub fn offline() -> Result<()> {
    let base = 0x1001_6000_0000_0000;
    for case in cases() {
        case.plan([1, 2, 3].map(|i| base + (i << 28)))?;
        if case.gap == 0 && !(case.c_bytes() / 4).is_multiple_of(128 * 128) {
            return Err("the reader needs whole matrices".into());
        }
    }
    println!("PASS offline plans");
    Ok(())
}

struct Data {
    a: ResidentBuffer,
    b: ResidentBuffer,
    /// Second operand of every reader.
    x: ResidentBuffer,
    c: ResidentBuffer,
    d: ResidentBuffer,
}

fn alloc(s: &mut DagSession) -> Result<Data> {
    let sizes = |i: usize| {
        let bytes = cases().into_iter().map(|c| {
            let width = if c.fp8 || i == 2 { 1 } else { 2 };
            width * c.elements()[i] + 2 * PAD
        });
        bytes.max().unwrap() as u64
    };
    let outputs = cases().into_iter().map(|c| c.slot() * c.products).max();
    let outputs = outputs.unwrap() as u64;
    let mut hbm = |bytes| s.alloc_hbm_aligned(bytes, PAD as u64);
    Ok(Data {
        a: hbm(sizes(0))?,
        b: hbm(sizes(1))?,
        x: hbm(4 * STACK as u64)?,
        c: hbm(outputs)?,
        d: hbm(outputs)?,
    })
}

type Kernels<'a> = (&'a Authenticated<'a>, StagedKernel);

/// Every product, each followed by launches that read all of its output.
fn nodes(
    b: &DagBinder<'_>,
    data: &Data,
    case: Case,
    readers: Option<Kernels<'_>>,
) -> Result<Vec<Node>> {
    let free = |op| Node { op, after: vec![] };
    let mut out = vec![];
    for i in 0..case.products {
        let at = i * case.slot() + PAD;
        let [a, w, c] = [data.a, data.b, data.c].map(|v| v.address());
        let bases = [a + PAD as u64, w + PAD as u64, c + at as u64];
        out.push(free(Operation::Fp32(case.plan(bases)?)));
        let Some((auth, staged)) = readers else {
            continue;
        };
        for start in (0..case.c_bytes() / 4).step_by(STACK) {
            let words = STACK.min(case.c_bytes() / 4 - start);
            let batch = (words / (128 * 128)) as u32;
            let view = |v: ResidentBuffer, at: usize| -> Result<Tensor> {
                let span: Span = v.subspan(at as u64, 4 * words as u64)?;
                Ok(Tensor::dense(span, &[128, 128, batch])?)
            };
            let tensors = [
                view(data.c, at + 4 * start)?,
                view(data.x, 0)?,
                view(data.d, at + 4 * start)?,
            ];
            let grid = IndexSpace {
                base: [0; 5],
                grid: [2, 128, batch, 1, 1],
                box_size: [2, 128, batch.div_ceil(24), 1, 1],
                first_tpc: 0,
            };
            let launch = b.tpc_launch(staged, auth, &tensors, &[], grid, Cache::Prefetch)?;
            out.push(free(Operation::Tpc(launch)));
        }
    }
    Ok(out)
}

/// Upload `noise` to both outputs, run once, and return them.
fn outputs(
    s: &mut DagSession,
    data: &Data,
    case: Case,
    p: &PreparedDag,
    seed: u32,
    want: [u32; 3],
) -> Result<[Vec<u8>; 2]> {
    let size = case.slot() * case.products;
    for (v, seed) in [(data.c, seed), (data.d, seed + 1)] {
        s.upload_range(v, 0, &noise(size, seed))?;
    }
    call(s, p, want)?;
    Ok([
        s.download_range(data.c, 0, size as u64)?,
        s.download_range(data.d, 0, size as u64)?,
    ])
}

fn call(s: &mut DagSession, p: &PreparedDag, want: [u32; 3]) -> Result<u128> {
    let r = s.run(p)?;
    // A Compact owner may first realign its queue cursor for one credit.
    let resets = r.compute_increments.wrapping_sub(p.increments());
    if resets > u32::from(want[0] != 0)
        || r.sobs[..2] != p.counters()
        || r.sobs[2..] != [0; 6]
        || [r.mme_patched, r.mme_skipped, r.mme_passthrough] != want
    {
        return Err(format!("unexpected completion {r:?}, tiles {want:?}").into());
    }
    Ok(r.submit_to_drain.as_nanos())
}

/// The bytes outside the products must be those uploaded before. The
/// readers must have seen the final value of every element.
fn check(case: Case, got: &[Vec<u8>; 2], seed: u32, x: Option<&[u8]>, label: &str) -> Result<()> {
    let [_, _, n] = case.dims;
    let pitch = case.pitches()[2];
    let mut want = [noise(got[0].len(), seed), noise(got[1].len(), seed + 1)];
    for i in 0..case.products {
        let base = i * case.slot() + PAD;
        for row in 0..case.dims[0] {
            let at = base + 4 * row * pitch;
            want[0][at..at + 4 * n].copy_from_slice(&got[0][at..at + 4 * n]);
        }
        let Some(x) = x else { continue };
        let all = base..base + case.c_bytes();
        for (d, c) in want[1][all.clone()]
            .chunks_mut(4 * STACK)
            .zip(got[0][all].chunks(4 * STACK))
        {
            for (d, (c, x)) in d.chunks_exact_mut(4).zip(floats(c).zip(floats(x))) {
                d.copy_from_slice(&(c + x).to_le_bytes());
            }
        }
    }
    same(&got[0], &want[0], &format!("{label}: gaps and guards"))?;
    same(&got[1], &want[1], &format!("{label}: readers"))
}

/// Bytes without the uploaded noise, to compare two runs.
fn product_bytes(case: Case, got: &[u8]) -> Vec<u8> {
    let pitch = 4 * case.pitches()[2];
    let mut out = vec![];
    for i in 0..case.products {
        let at = i * case.slot() + PAD;
        for row in got[at..at + case.c_bytes()].chunks_exact(pitch) {
            out.extend_from_slice(&row[..4 * case.dims[2]]);
        }
    }
    out
}

fn with_kernel(path: &str, f: impl FnOnce(&Authenticated<'_>) -> Result<()>) -> Result<()> {
    offline()?;
    let mut text = vec![];
    let file = std::fs::File::open(path)?;
    file.take(KERNEL_BYTES + 1).read_to_end(&mut text)?;
    f(&ADD.authenticate(Kernel::binary(&text)?)?)
}

pub fn run(path: &str, rounds: usize, reverse: bool) -> Result<()> {
    with_kernel(path, |auth| {
        let mut s = DagSession::open(DagConfig {
            hbm_bytes: 320 << 20,
            shared_bytes: 32 << 20,
        })?;
        let result = sweep(&mut s, auth, rounds, reverse);
        s.close()?;
        result?;
        println!("PASS rounds={rounds} reverse={reverse}");
        Ok(())
    })
}

/// One dispatch per tile, then the default lists, then stock windows.
const ARMS: [&str; 3] = ["tiles", "lists", "windows"];

fn sweep(s: &mut DagSession, auth: &Authenticated<'_>, rounds: usize, reverse: bool) -> Result<()> {
    let staged = s.stage_kernel(auth)?;
    let data = alloc(s)?;
    // Small numbers next to the products keep every bit of the sum.
    let x = operand(2 * STACK, 5, false);
    let x: Vec<u8> = floats(&x)
        .map(|v| if v.is_finite() { v } else { 1.0 })
        .flat_map(|v| v.clamp(-1e6, 1e6).to_le_bytes())
        .collect();
    s.upload_range(data.x, 0, &x)?;
    let pages = s.free_command_pages();
    // A program that needs too many completions names the product.
    let wide = cases().into_iter().find(|c| c.tiles == 72).unwrap();
    let twice = |b: &DagBinder<'_>| -> Result<Vec<Node>> {
        let mut out = nodes(b, &data, wide, None)?;
        let c = data.d.address() + PAD as u64;
        let [a, w] = [data.a, data.b].map(|v| v.address() + PAD as u64);
        out.push(Node {
            op: Operation::Fp32(wide.plan([a, w, c])?),
            after: vec![],
        });
        Ok(out)
    };
    let err = s
        .prepare_mixed_pipeline(twice)
        .err()
        .ok_or("144 dispatches fit")?;
    if !matches!(
        err.downcast_ref(),
        Some(PacketError::Tiles {
            tiles: 72,
            completions: 72,
            total: 144,
            limit: 127,
            ..
        })
    ) {
        return Err(err);
    }
    println!("REFUSED {err}");
    let p = s.prepare_tiled_mixed_pipeline(twice)?;
    println!(
        "ACCEPTED {} completions, {} pages",
        p.increments(),
        p.command_pages()
    );
    s.release(p)?;
    let mut all: Vec<_> = cases().into_iter().enumerate().collect();
    if reverse {
        all.reverse();
    }
    for (id, case) in all {
        let [ea, eb, _] = case.elements();
        for (v, len, seed) in [(data.a, ea, 21), (data.b, eb, 22)] {
            let mut bytes = noise(PAD, seed);
            bytes.extend(operand(len, seed + 100 * id as u32, case.fp8));
            s.upload_range(v, 0, &bytes)?;
        }
        for reading in [false, true] {
            if reading && case.gap != 0 {
                continue;
            }
            let readers = reading.then_some((auth, staged));
            let bind =
                |b: &DagBinder<'_>| b.with_tiled_dependencies(nodes(b, &data, case, readers)?);
            let plans = [
                s.prepare_mixed_pipeline(bind)?,
                s.prepare_tiled_mixed_pipeline(bind)?,
                s.prepare_tiled_windows(bind)?,
            ];
            compare(
                s,
                &data,
                case,
                id,
                (reading, &x),
                &plans,
                [0; 2],
                (rounds, reverse),
            )?;
            for p in plans {
                s.verify_program(&p)?;
                s.release(p)?;
            }
        }
        if s.free_command_pages() != pages {
            return Err("command pages retained".into());
        }
    }
    Ok(())
}

/// `routed` holds the patched and skipped slots of the program.
#[allow(clippy::too_many_arguments)]
fn compare(
    s: &mut DagSession,
    data: &Data,
    case: Case,
    id: usize,
    (reading, x): (bool, &[u8]),
    plans: &[PreparedDag],
    routed: [u32; 2],
    (rounds, reverse): (usize, bool),
) -> Result<()> {
    let tiles = case.tiles * case.products as u32;
    let want = [routed[0], routed[1], tiles];
    let mut control: Option<Vec<u8>> = None;
    let mut words = 0;
    for (p, arm) in plans.iter().zip(ARMS) {
        // Different noise twice, so that a missing store cannot match.
        for seed in [31, 41] {
            let label = format!("{case:?} reading={reading} {arm}");
            let got = outputs(s, data, case, p, seed, want)?;
            check(case, &got, seed, reading.then_some(x), &label)?;
            let product = product_bytes(case, &got[0]);
            words += product.len() / 4;
            same(
                &product,
                control.get_or_insert_with(|| product.clone()),
                &label,
            )?;
        }
    }
    let mut times = vec![vec![]; plans.len()];
    for round in 0..rounds {
        for pos in 0..plans.len() {
            let arm = if reverse ^ (round % 2 == 1) {
                plans.len() - 1 - pos
            } else {
                pos
            };
            times[arm].push(call(s, &plans[arm], want)?.to_string());
        }
    }
    let [m, k, n] = case.dims;
    for ((p, arm), t) in plans.iter().zip(ARMS).zip(times) {
        println!(
            "ROW,{},{id},{m},{k},{n},{:?},{:?},{},{},{},{reading},{tiles},{arm},{},{},{}",
            if reverse { "reverse" } else { "forward" },
            case.layout,
            case.cut,
            if case.fp8 { "FP8" } else { "BF16" },
            case.gap,
            case.products,
            p.increments(),
            p.command_pages(),
            t.join(" ")
        );
    }
    println!("CHECKED {id} reading={reading} words={words}");
    Ok(())
}

/// The same products between two routed trains on a Compact owner.
pub fn routed(path: &str, rounds: usize, reverse: bool) -> Result<()> {
    with_kernel(path, |auth| {
        g2cf_exec::runtime::dag_sram_b_preflight()?;
        let mut s = DagSession::open_compact_mme_sram_b(DagConfig {
            hbm_bytes: 384 << 20,
            shared_bytes: 32 << 20,
        })?;
        let result = routed_sweep(&mut s, auth, rounds, reverse);
        s.close()?;
        result?;
        println!("PASS routed rounds={rounds} reverse={reverse}");
        Ok(())
    })
}

fn routed_sweep(
    s: &mut DagSession,
    auth: &Authenticated<'_>,
    rounds: usize,
    reverse: bool,
) -> Result<()> {
    let staged = s.stage_kernel(auth)?;
    let data = alloc(s)?;
    let x = vec![0u8; 4 * STACK];
    s.upload_range(data.x, 0, &x)?;
    // 64 x 128 by 128 x 12288, three column tiles.
    let train = Case {
        dims: [64, 128, 12288],
        layout: BLayout::Nk,
        cut: Cut::Plain,
        fp8: false,
        gap: 0,
        products: 1,
        tiles: 3,
    };
    let [ea, eb, _] = train.elements();
    let ta = s.alloc_hbm(2 * ea as u64)?;
    let tb = s.alloc_hbm(2 * eb as u64)?;
    let tc = [0, 1].map(|_| s.alloc_hbm(train.c_bytes() as u64));
    let [first, last] = tc;
    let tc = [first?, last?];
    s.upload_range(ta, 0, &operand(ea, 61, false))?;
    s.upload_range(tb, 0, &operand(eb, 62, false))?;
    let routes = s.alloc_compact_routes(4 * 256)?;
    let slots = train.tiles;
    let live = |slot: u32| {
        if slot % 3 == 1 {
            0
        } else {
            (64 << 16) | (slot % 3)
        }
    };
    for (id, case) in cases().into_iter().enumerate() {
        // One case per kind of cut. Two of them take more than one list.
        if case.fp8 || case.gap != 0 {
            continue;
        }
        let [ea, eb, _] = case.elements();
        for (v, len, seed) in [(data.a, ea, 21), (data.b, eb, 22)] {
            let mut bytes = noise(PAD, seed);
            bytes.extend(operand(len, seed + 100 * id as u32, case.fp8));
            s.upload_range(v, 0, &bytes)?;
        }
        let tiles = case.tiles * case.products as u32;
        let mut words = vec![0u32; 256];
        for slot in 0..slots {
            words[slot as usize] = live(slot);
            words[(slots + tiles + slot) as usize] = live(slot);
        }
        let words: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        s.upload_range(routes, 0, &words)?;
        let bind = |b: &DagBinder<'_>| -> Result<Vec<Node>> {
            let part = |i: usize, start: u32| -> Result<Node> {
                let bases = [ta, tb, tc[i]].map(|v| v.address());
                let span = routes.subspan(4 * u64::from(start), 4 * u64::from(slots))?;
                Ok(Node {
                    op: Operation::CompactMme(CompactTrain::from_fp32(train.plan(bases)?, span)?),
                    after: vec![],
                })
            };
            let mut all = vec![part(0, 0)?];
            all.extend(nodes(b, &data, case, Some((auth, staged)))?);
            all.push(part(1, slots + tiles)?);
            b.with_tiled_dependencies(all)
        };
        let plans = [
            s.prepare_mixed_pipeline(bind)?,
            s.prepare_tiled_mixed_pipeline(bind)?,
        ];
        // The trains store the same bytes under both programs.
        let mut stored: Option<Vec<u8>> = None;
        for p in &plans {
            for v in tc {
                s.upload_range(v, 0, &noise(train.c_bytes(), 71))?;
            }
            call(s, p, [4, 2, tiles])?;
            for v in tc {
                let got = s.download_range(v, 0, train.c_bytes() as u64)?;
                if got == noise(train.c_bytes(), 71) {
                    return Err("a train stored nothing".into());
                }
                same(&got, stored.get_or_insert_with(|| got.clone()), "train")?;
            }
        }
        compare(
            s,
            &data,
            case,
            id,
            (true, &x),
            &plans,
            [4, 2],
            (rounds, reverse),
        )?;
        for p in plans {
            s.verify_program(&p)?;
            s.release(p)?;
        }
    }
    s.restore_mme_passthrough()?;
    Ok(())
}
