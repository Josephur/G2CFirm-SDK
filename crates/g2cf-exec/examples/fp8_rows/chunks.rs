// SPDX-License-Identifier: MIT OR Apache-2.0
//! Chunks of N×K scores of the full height through two score buffers in
//! turn, each read by vector-core launches before its next rewrite.
use super::{
    live::{PAD, call, noise, same},
    plans::{Arm, Case, Data, Result, shuffled, tiles},
};
use g2cf_exec::{
    arena::{Arena, Span},
    kernel::Kernel,
    packets::{
        PacketError,
        dag::{Dag, Node, Operation},
    },
    runtime::dag::{DagConfig, DagSession},
    tpc::{
        Authenticated, Cache, Element, IndexSpace, KERNEL_BYTES, KernelSpec, Launch, Operand,
        Tensor,
        native::{Plan, Pointwise},
    },
};
use std::io::Read;

const CHUNKS: usize = 4;
const SHAPE: [u32; 3] = [4096, 512, 4096];
const ARMS: [Arm; 3] = [Arm::Std, Arm::Block(512), Arm::Loop];
/// Largest stack that one launch of the FP32 reader takes, in bytes.
const STACK: u64 = 4 * 128 * 128 * 256;
const COPY: Plan = Plan {
    kernel: Pointwise::Bf16Copy,
    unroll: 1,
};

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

fn case(fp32: bool) -> Case {
    Case {
        shape: SHAPE,
        fp32,
        sram: false,
        bias: [7; 2],
    }
}

/// Offsets into one HBM buffer. Every matrix has guards on both sides.
struct Places {
    a: u64,
    b: [u64; CHUNKS],
    /// Second operand of the FP32 reader.
    x: u64,
    score: [u64; 2],
    out: [u64; CHUNKS],
    total: u64,
}

impl Places {
    fn new(case: Case) -> Self {
        let mut total = 0;
        let mut take = |bytes: u64| {
            let at = total + PAD as u64;
            total = (at + bytes + PAD as u64).next_multiple_of(PAD as u64);
            at
        };
        let [a, b, c] = case.bytes().map(|v| v as u64);
        let (a, b, x) = (take(a), [0; CHUNKS].map(|_| take(b)), take(STACK));
        let (score, out) = ([0; 2].map(|_| take(c)), [0; CHUNKS].map(|_| take(c)));
        Self {
            a,
            b,
            x,
            score,
            out,
            total,
        }
    }
}

type Reader<'a> = &'a dyn Fn(&[Tensor], IndexSpace) -> Result<Launch>;

/// Launches that together read one whole score buffer. The BF16 copy takes
/// it in one launch, the FP32 add in stacks of 1024 rows.
fn readers(
    p: &Places,
    data: Span,
    fp32: bool,
    i: usize,
    launch: Reader<'_>,
) -> Result<Vec<Launch>> {
    let bytes = case(fp32).bytes()[2] as u64;
    let [from, to] = [p.score[i % 2], p.out[i]];
    if !fp32 {
        let rows = (bytes / 256) as u32;
        let view =
            |at| -> Result<Tensor> { Ok(Tensor::dense(data.subspan(at, bytes)?, &[128, rows])?) };
        let grid = IndexSpace {
            base: [0; 5],
            grid: [1, rows, 1, 1, 1],
            box_size: [1, rows.div_ceil(24), 1, 1, 1],
            first_tpc: 0,
        };
        return Ok(vec![launch(&[view(from)?, view(to)?], grid)?]);
    }
    let grid = IndexSpace {
        base: [0; 5],
        grid: [2, 128, 256, 1, 1],
        box_size: [2, 128, 11, 1, 1],
        first_tpc: 0,
    };
    let view =
        |at| -> Result<Tensor> { Ok(Tensor::dense(data.subspan(at, STACK)?, &[128, 128, 256])?) };
    (0..bytes / STACK)
        .map(|j| {
            launch(
                &[view(from + j * STACK)?, view(p.x)?, view(to + j * STACK)?],
                grid,
            )
        })
        .collect()
}

/// Every rewrite of a score buffer follows the readers of its old contents.
fn graph(p: &Places, data: Span, fp32: bool, arm: Arm, launch: Reader<'_>) -> Result<Vec<Node>> {
    let mut nodes: Vec<Node> = vec![];
    let mut reading: [Vec<usize>; 2] = [vec![], vec![]];
    for i in 0..CHUNKS {
        let bases = [p.a, p.b[i], p.score[i % 2]].map(|v| data.address() + v);
        for op in case(fp32).product(arm, bases)? {
            let after = reading[i % 2].clone();
            nodes.push(Node { op, after });
        }
        reading[i % 2].clear();
        for launch in readers(p, data, fp32, i, launch)? {
            reading[i % 2].push(nodes.len());
            nodes.push(Node {
                op: Operation::Tpc(launch),
                after: vec![],
            });
        }
    }
    Ok(nodes)
}

fn slots(p: &Places, data: Span, fp32: bool) -> Result<[Span; 2]> {
    let bytes = case(fp32).bytes()[2] as u64;
    let [x, y] = p.score.map(|at| data.subspan(at, bytes));
    Ok([x?, y?])
}

/// The plans and their edges, without the vendor-compiled FP32 kernel.
pub fn offline(fp32: bool) -> Result<()> {
    if fp32 {
        return Ok(());
    }
    let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 1 << 30)?;
    let code = hbm.persistent(KERNEL_BYTES, KERNEL_BYTES)?;
    let p = Places::new(case(fp32));
    let data = hbm.persistent(p.total, PAD as u64)?;
    let text = COPY.emit()?;
    let auth = COPY.authenticate(Kernel::binary(&text)?)?;
    for arm in ARMS {
        let nodes = graph(&p, data, fp32, arm, &|t, g| {
            Ok(auth.launch(&[data, code], code, t, &[], g, Cache::Prefetch)?)
        })?;
        let slots = slots(&p, data, fp32)?;
        let nodes = Dag::with_tiled_reuse(nodes, &[data], &slots);
        // The copy reads a whole buffer, which 2048-row parts would
        // rewrite one after the other.
        if nodes.is_ok() == (arm == Arm::Std) {
            return Err(format!("{arm:?}: unexpected reuse check").into());
        }
        if let Ok(nodes) = nodes {
            let pages = Dag::tiled_window_pages(&nodes, &slots, 128)?;
            println!("CHUNKS {arm:?}: {} nodes, {pages} pages", nodes.len());
        }
    }
    Ok(())
}

pub fn run(path: &str, rounds: usize, reverse: bool) -> Result<()> {
    super::plans::offline()?;
    let mut text = vec![];
    let file = std::fs::File::open(path)?;
    file.take(KERNEL_BYTES + 1).read_to_end(&mut text)?;
    let add = ADD.authenticate(Kernel::binary(&text)?)?;
    let text = COPY.emit()?;
    let copy = COPY.authenticate(Kernel::binary(&text)?)?;
    // Both graphs keep their buffers until the session closes.
    let total: u64 = [false, true]
        .map(|v| Places::new(case(v)).total)
        .iter()
        .sum();
    let mut s = DagSession::open(DagConfig {
        hbm_bytes: total + (16 << 20),
        shared_bytes: 32 << 20,
    })?;
    let stores = if reverse {
        [true, false]
    } else {
        [false, true]
    };
    let result = stores.into_iter().try_for_each(|fp32| {
        let auth = if fp32 { &add } else { &copy };
        sweep(&mut s, auth, fp32, rounds, reverse)
    });
    s.close()?;
    result?;
    println!("PASS chunks rounds={rounds} reverse={reverse}");
    Ok(())
}

fn words(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    let words = bytes.chunks_exact(4);
    words.map(|v| f32::from_le_bytes(v.try_into().unwrap()))
}

fn sweep(
    s: &mut DagSession,
    auth: &Authenticated<'_>,
    fp32: bool,
    rounds: usize,
    reverse: bool,
) -> Result<()> {
    let case = case(fp32);
    let p = Places::new(case);
    let staged = s.stage_kernel(auth)?;
    let hbm = s.alloc_hbm_aligned(p.total, PAD as u64)?;
    let data = hbm.subspan(0, p.total)?;
    // Everything starts as noise, so the guards are known bytes.
    let mut image = noise(p.total as usize, 0x0134_7001);
    let at = |v: u64, len: usize| v as usize..v as usize + len;
    let order = shuffled(SHAPE[1], 0x0134_7002);
    for (i, &b) in p.b.iter().enumerate() {
        let [left, right] = Data::Cancel.operands(SHAPE, &order, 0x0134_7003 + i as u32);
        // One set of left operands for every chunk.
        if i == 0 {
            image[at(p.a, left.len())].copy_from_slice(&left);
        }
        image[at(b, right.len())].copy_from_slice(&right);
    }
    for (i, v) in image[at(p.x, STACK as usize)]
        .chunks_exact_mut(4)
        .enumerate()
    {
        v.copy_from_slice(&((i % 8191) as f32 * 0.37 - 1500.0).to_le_bytes());
    }
    s.upload_range(hbm, 0, &image)?;
    let bytes = case.bytes()[2];
    // Expected scores come from the ordinary tiles, one product per call.
    let mut scores = vec![];
    for i in 0..CHUNKS {
        let bases = [p.a, p.b[i], p.out[i]].map(|v| data.address() + v);
        let ops = case.product(Arm::Std, bases)?;
        let count = ops.iter().map(tiles).sum();
        let nodes: Vec<_> = ops
            .into_iter()
            .map(|op| Node { op, after: vec![] })
            .collect();
        let program = s.prepare_tiled_windows(|b| b.with_tiled_dependencies(nodes))?;
        call(s, &program, count)?;
        s.release(program)?;
        scores.push(s.download_range(hbm, p.out[i], bytes as u64)?);
    }
    let mut want = image.clone();
    for (i, score) in scores.iter().enumerate() {
        want[at(p.score[i % 2], bytes)].copy_from_slice(score);
        let out = &mut want[at(p.out[i], bytes)];
        if fp32 {
            let x = &image[at(p.x, STACK as usize)];
            for (out, c) in out.chunks_mut(x.len()).zip(score.chunks(x.len())) {
                for (out, (c, x)) in out.chunks_exact_mut(4).zip(words(c).zip(words(x))) {
                    out.copy_from_slice(&(c + x).to_le_bytes());
                }
            }
        } else {
            out.copy_from_slice(score);
        }
    }
    let slots = slots(&p, data, fp32)?;
    let mut arms = vec![];
    for arm in ARMS {
        // The whole-buffer reader refuses the 2048-row parts.
        if arm == Arm::Std && !fp32 {
            continue;
        }
        let mut count = 0;
        let program = s.prepare_tiled_windows_reusing(&slots, |b| {
            let nodes = graph(&p, data, fp32, arm, &|t, g| {
                b.tpc_launch(staged, auth, t, &[], g, Cache::Prefetch)
            })?;
            count = nodes.iter().map(|n| tiles(&n.op)).sum();
            b.with_tiled_reuse(nodes, &slots)
        })?;
        s.verify_program(&program)?;
        arms.push((arm, program, count, vec![]));
    }
    let count = arms.len();
    for round in 0..rounds + 4 {
        for pos in 0..count {
            let turn = (pos + round / 2) % count;
            let i = if reverse ^ (round % 2 != 0) {
                count - 1 - turn
            } else {
                turn
            };
            let (arm, program, tiles, times) = &mut arms[i];
            // The first two and last two rounds check all bytes, starting
            // from noise in both score buffers and every reader output.
            let checked = round < 2 || round >= rounds + 2;
            if checked {
                s.upload_range(hbm, 0, &image)?;
            }
            let ns = call(s, program, *tiles)?;
            if checked {
                let got = s.download_range(hbm, 0, p.total)?;
                same(&got, &want, &format!("{arm:?} fp32={fp32} round {round}"))?;
            } else {
                times.push(ns.to_string());
            }
        }
    }
    for (arm, program, tiles, times) in arms {
        println!(
            "CHUNK,{},{},{},{},{},{CHUNKS},{arm:?},{tiles},{},{},{}",
            if reverse { "reverse" } else { "forward" },
            SHAPE[0],
            SHAPE[1],
            SHAPE[2],
            if fp32 { "FP32" } else { "BF16" },
            program.increments(),
            program.command_pages(),
            times.join(" ")
        );
        s.verify_program(&program)?;
        s.release(program)?;
    }
    println!(
        "CHECKED chunks fp32={fp32} bytes={}",
        4 * count * p.total as usize
    );
    Ok(())
}
