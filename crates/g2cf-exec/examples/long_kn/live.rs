// SPDX-License-Identifier: MIT OR Apache-2.0
use super::model::{bytes, mix, noise, operand, sums, wide};
use g2cf_exec::{
    kernel::Kernel,
    packets::{
        PacketError,
        dag::{Node, Operation},
    },
    runtime::dag::{DagBinder, DagConfig, DagSession, PreparedDag, ResidentBuffer, StagedKernel},
    tpc::{Authenticated, Cache, Element, IndexSpace, KERNEL_BYTES, KernelSpec, Operand, Tensor},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix};
use std::io::Read;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const PAD: usize = 4096;
const MAX_K: usize = 32768;
const MAX_N: usize = 256;
const MAX_ROWS: usize = 2048;
/// Products of each program, sharing A and B.
const PRODUCTS: usize = 2;
/// 4096 and 8192 are earlier lengths and serve as controls.
const KS: [usize; 9] = [4096, 4224, 8192, 8320, 12288, 16384, 24704, 32640, MAX_K];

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

/// M, and whether both engines split the rows.
type Rows = (usize, bool);

fn heights(k: usize, n: usize) -> Vec<Rows> {
    let mut out = vec![
        (1, false),
        (8, false),
        (64, false),
        (100, false),
        (512, false),
        (16, true),
        (512, true),
        (528, true),
        (1024, true),
    ];
    if (k, n) == (MAX_K, MAX_N) {
        out.push((MAX_ROWS, true));
    }
    out
}

fn plan((m, split): Rows, k: usize, n: usize, [a, b, c]: [u64; 3]) -> Result<Fp32Gemm> {
    let size = |rows: usize, step: usize, bytes: usize| (rows * step * bytes) as u64;
    let g = Fp32Gemm::new(
        m as u32,
        k as u32,
        n as u32,
        BLayout::Kn,
        Bf16Matrix::new(a, size(m, k, 2), k as u32),
        Bf16Matrix::new(b, size(k, n, 2), n as u32),
        Fp32Matrix::new(c, size(m, n, 4), n as u32),
    )?;
    let g = if split {
        g.with_split_rows().ok_or("split rows refused")?
    } else {
        g
    };
    let tiles = m.div_ceil(if split { 512 } else { 64 });
    if g.tile_count() as usize != tiles {
        return Err(format!("{m} x {k} x {n}: {} tiles", g.tile_count()).into());
    }
    Ok(g)
}

pub fn offline() -> Result<()> {
    let base = 0x1001_6000_0000_0000;
    for k in KS {
        for n in [128, 256] {
            for rows in heights(k, n) {
                plan(rows, k, n, [1, 2, 3].map(|i| base + (i << 28)))?;
            }
        }
    }
    // One step of the model rounds once: 2^24 + (1 + 1/16) rounds up, while
    // adding the two products one at a time would lose both.
    let (a, b) = ([0x3f80, 0x3d80, 0, 0, 0, 0, 0, 0], [0x3f80; 8]);
    let first = [0x4b80, 0, 0, 0, 0, 0, 0, 0];
    let a: Vec<u16> = first.into_iter().chain(a).collect();
    let b: Vec<u16> = [0x3f80; 8].into_iter().chain(b).collect();
    if sums(&a, &b, 16, 1) != [16_777_218.0] {
        return Err("host model".into());
    }
    println!("PASS offline plans");
    Ok(())
}

fn slot(m: usize, n: usize) -> usize {
    4 * m * n + 2 * PAD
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
    let out = PRODUCTS * slot(MAX_ROWS, MAX_N);
    let mut hbm = |bytes: usize| s.alloc_hbm_aligned(bytes as u64, PAD as u64);
    Ok(Data {
        a: hbm(2 * MAX_ROWS * MAX_K)?,
        b: hbm(2 * MAX_K * MAX_N)?,
        x: hbm(4 * MAX_ROWS * MAX_N)?,
        c: hbm(out)?,
        d: hbm(out)?,
    })
}

type Reader<'a> = (&'a Authenticated<'a>, StagedKernel);

/// Only whole 128 × 128 matrices fit the reader.
fn readable(m: usize, n: usize) -> bool {
    (m * n).is_multiple_of(128 * 128)
}

fn nodes(
    b: &DagBinder<'_>,
    data: &Data,
    rows: Rows,
    [k, n]: [usize; 2],
    products: usize,
    reader: Option<Reader<'_>>,
) -> Result<Vec<Node>> {
    let free = |op| Node { op, after: vec![] };
    let m = rows.0;
    let mut out = vec![];
    for i in 0..products {
        let at = (i * slot(m, n) + PAD) as u64;
        let bases = [data.a.address(), data.b.address(), data.c.address() + at];
        out.push(free(Operation::Fp32(plan(rows, k, n, bases)?)));
        let Some((auth, staged)) = reader.filter(|_| readable(m, n)) else {
            continue;
        };
        let batch = (m * n / (128 * 128)) as u32;
        let view = |v: ResidentBuffer, at: u64| -> Result<Tensor> {
            let span = v.subspan(at, 4 * (m * n) as u64)?;
            Ok(Tensor::dense(span, &[128, 128, batch])?)
        };
        let tensors = [view(data.c, at)?, view(data.x, 0)?, view(data.d, at)?];
        let grid = IndexSpace {
            base: [0; 5],
            grid: [2, 128, batch, 1, 1],
            box_size: [2, 128, batch.div_ceil(24), 1, 1],
            first_tpc: 0,
        };
        let launch = b.tpc_launch(staged, auth, &tensors, &[], grid, Cache::Prefetch)?;
        out.push(free(Operation::Tpc(launch)));
    }
    Ok(out)
}

fn call(s: &mut DagSession, p: &PreparedDag, tiles: usize) -> Result<u128> {
    let r = s.run(p)?;
    if r.compute_increments != p.increments()
        || r.sobs[..2] != p.counters()
        || r.sobs[2..] != [0; 6]
        || [r.mme_patched, r.mme_skipped, r.mme_passthrough] != [0, 0, tiles as u32]
    {
        return Err(format!("unexpected completion {r:?}, {tiles} tiles").into());
    }
    Ok(r.submit_to_drain.as_nanos())
}

fn same(got: &[u8], want: &[u8], label: &str) -> Result<()> {
    if got == want {
        return Ok(());
    }
    let bad = got.chunks(4).zip(want.chunks(4)).filter(|(a, b)| a != b);
    let at = got.iter().zip(want).position(|(a, b)| a != b);
    Err(format!("{label}: {} words differ, first byte {at:?}", bad.count()).into())
}

/// Run the products under all three graph policies on outputs filled with
/// noise. The complete buffers, with 4 KiB guards around every product,
/// must equal the noise overwritten by the sums and by the readers.
fn verify(
    s: &mut DagSession,
    data: &Data,
    reader: Reader<'_>,
    rows: Rows,
    dims: [usize; 2],
    want: &[f32],
    x: &[f32],
) -> Result<usize> {
    let (m, n) = (rows.0, dims[1]);
    let want = &want[..m * n];
    let size = PRODUCTS * slot(m, n);
    let bind = |b: &DagBinder<'_>| {
        b.with_tiled_dependencies(nodes(b, data, rows, dims, PRODUCTS, Some(reader))?)
    };
    let plans = [
        ("mixed", s.prepare_mixed_pipeline(bind)?),
        ("tiled mixed", s.prepare_tiled_mixed_pipeline(bind)?),
        ("tiled windows", s.prepare_tiled_windows(bind)?),
    ];
    let tiles = PRODUCTS * m.div_ceil(if rows.1 { 512 } else { 64 });
    let mut words = 0;
    for (name, p) in &plans {
        for seed in [31, 41] {
            let label = format!("{rows:?} {dims:?} {name}");
            let mut expected = [noise(size, seed), noise(size, seed + 1)];
            for (v, bytes) in [data.c, data.d].into_iter().zip(&expected) {
                s.upload_range(v, 0, bytes)?;
            }
            call(s, p, tiles)?;
            for i in 0..PRODUCTS {
                let at = i * slot(m, n) + PAD;
                let put = |out: &mut [u8], sums: &mut dyn Iterator<Item = f32>| {
                    for (out, v) in out[at..at + 4 * m * n].chunks_exact_mut(4).zip(sums) {
                        out.copy_from_slice(&v.to_le_bytes());
                    }
                };
                put(&mut expected[0], &mut want.iter().copied());
                if readable(m, n) {
                    put(
                        &mut expected[1],
                        &mut want.iter().zip(x).map(|(a, b)| a + b),
                    );
                }
            }
            for (v, (bytes, kind)) in [data.c, data.d]
                .into_iter()
                .zip(expected.iter().zip(["products", "readers"]))
            {
                let got = s.download_range(v, 0, size as u64)?;
                same(&got, bytes, &format!("{label} {kind}"))?;
            }
            words += PRODUCTS * m * n;
        }
        s.verify_program(p)?;
    }
    for (_, p) in plans {
        s.release(p)?;
    }
    Ok(words)
}

fn check(s: &mut DagSession, auth: &Authenticated<'_>) -> Result<()> {
    let reader = (auth, s.stage_kernel(auth)?);
    let data = alloc(s)?;
    let x: Vec<f32> = (0..MAX_ROWS * MAX_N)
        .map(|i| f32::from_bits(0x3f80_0000 | (mix(i as u32) >> 9)))
        .collect();
    let bits: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    s.upload_range(data.x, 0, &bits)?;
    let pages = s.free_command_pages();
    let mut total = 0;
    for k in KS {
        for n in [256, 128] {
            let dims = [k, n];
            let all = heights(k, n);
            let most = all.iter().map(|r| r.0).max().unwrap();
            let seed = (k * 4 + n) as u32;
            let a = operand(most * k, seed);
            let b = operand(k * n, seed + 1);
            s.upload_range(data.a, 0, &bytes(&a))?;
            s.upload_range(data.b, 0, &bytes(&b))?;
            // The rows of a lower product are the first rows of a higher one.
            let want = sums(&a, &b, k, n);
            for rows in all {
                let words = verify(s, &data, reader, rows, dims, &want, &x)?;
                total += words;
                println!("SUMS,{},{k},{n},{},{words}", rows.0, rows.1);
            }

            // One weight of 1 per row returns that row of B, whatever the
            // accumulation rule.
            let spots = [0, 7, 8, k / 2 - 1, k / 2, k - 9, k - 8, k - 1];
            let mut a = vec![0u16; 512 * k];
            let mut want = vec![];
            for row in 0..512 {
                let at = spots[row % 8];
                a[row * k + at] = 0x3f80;
                want.extend(b[at * n..(at + 1) * n].iter().map(|&v| wide(v)));
            }
            s.upload_range(data.a, 0, &bytes(&a))?;
            for rows in [(8, false), (64, false), (512, true)] {
                let words = verify(s, &data, reader, rows, dims, &want, &x)?;
                total += words;
                println!("SPOTS,{},{k},{n},{},{words}", rows.0, rows.1);
            }
        }
    }
    total += padding(s, &data)?;
    if s.free_command_pages() != pages {
        return Err("command pages retained".into());
    }
    println!("CHECKED {total} output words");
    Ok(())
}

/// Run one tiled mixed program and return the first product.
fn output(s: &mut DagSession, data: &Data, rows: Rows, dims: [usize; 2]) -> Result<Vec<u8>> {
    let bytes = 4 * rows.0 * dims[1];
    s.upload_range(data.c, 0, &noise(bytes + 2 * PAD, 51))?;
    let p = s.prepare_tiled_mixed_pipeline(|b| nodes(b, data, rows, dims, 1, None))?;
    call(s, &p, rows.0.div_ceil(if rows.1 { 512 } else { 64 }))?;
    s.release(p)?;
    s.download_range(data.c, PAD as u64, bytes as u64)
}

/// The 4,096 positions of an earlier shape, packed or spread in groups of
/// eight over a longer reduction with zero weights between them. Compares
/// device results only.
fn padding(s: &mut DagSession, data: &Data) -> Result<usize> {
    const PACKED: usize = 4096;
    let n = MAX_N;
    let heights = [(8, false), (64, false), (512, true)];
    let a = operand(512 * PACKED, 71);
    let b = operand(PACKED * n, 72);
    s.upload_range(data.a, 0, &bytes(&a))?;
    s.upload_range(data.b, 0, &bytes(&b))?;
    let mut packed = vec![];
    for rows in heights {
        packed.push(output(s, data, rows, [PACKED, n])?);
    }
    let mut total = 0;
    for k in [8320, 16384, MAX_K] {
        // 512 ordered groups, chosen by the rank of a hash.
        let mut groups: Vec<_> = (0..k / 8).collect();
        groups.sort_unstable_by_key(|&g| mix(g as u32 ^ k as u32));
        groups.truncate(PACKED / 8);
        groups.sort_unstable();
        let mut wide_a = vec![0u16; 512 * k];
        let mut wide_b = operand(k * n, 73);
        for (i, &g) in groups.iter().enumerate() {
            for row in 0..512 {
                let from = row * PACKED + 8 * i;
                wide_a[row * k + 8 * g..][..8].copy_from_slice(&a[from..from + 8]);
            }
            wide_b[8 * g * n..][..8 * n].copy_from_slice(&b[8 * i * n..][..8 * n]);
        }
        s.upload_range(data.a, 0, &bytes(&wide_a))?;
        s.upload_range(data.b, 0, &bytes(&wide_b))?;
        for (rows, want) in heights.into_iter().zip(&packed) {
            let got = output(s, data, rows, [k, n])?;
            same(&got, want, &format!("padding {rows:?} K={k}"))?;
            total += rows.0 * n;
            println!("PADDING,{},{k},{n},{},{}", rows.0, rows.1, rows.0 * n);
        }
    }
    Ok(total)
}

fn session(f: impl FnOnce(&mut DagSession) -> Result<()>) -> Result<()> {
    offline()?;
    let mut s = DagSession::open(DagConfig {
        hbm_bytes: 192 << 20,
        shared_bytes: 32 << 20,
    })?;
    let result = f(&mut s);
    s.close()?;
    result
}

pub fn run(path: &str) -> Result<()> {
    let mut text = vec![];
    let file = std::fs::File::open(path)?;
    file.take(KERNEL_BYTES + 1).read_to_end(&mut text)?;
    let auth = ADD.authenticate(Kernel::binary(&text)?)?;
    session(|s| check(s, &auth))?;
    println!("PASS check");
    Ok(())
}

/// Time from submit to drain of one product a program.
pub fn time(reverse: bool) -> Result<()> {
    const ROUNDS: usize = 40;
    session(|s| {
        let data = alloc(s)?;
        s.upload_range(data.a, 0, &bytes(&operand(512 * MAX_K, 81)))?;
        s.upload_range(data.b, 0, &bytes(&operand(MAX_K * MAX_N, 82)))?;
        let mut plans = vec![];
        for k in [4096, 8192, 16384, MAX_K] {
            for rows in [(8, false), (64, false), (512, false), (512, true)] {
                let p =
                    s.prepare_tiled_mixed_pipeline(|b| nodes(b, &data, rows, [k, MAX_N], 1, None))?;
                plans.push((rows, k, p, vec![]));
            }
        }
        for round in 0..ROUNDS {
            for i in 0..plans.len() {
                let i = if reverse ^ (round % 2 == 1) {
                    plans.len() - 1 - i
                } else {
                    i
                };
                let ((m, split), _, p, times) = &mut plans[i];
                let tiles = m.div_ceil(if *split { 512 } else { 64 });
                times.push(call(s, p, tiles)?);
            }
        }
        let leg = if reverse { "reverse" } else { "forward" };
        for ((m, split), k, p, times) in plans {
            let rows = if split { "split" } else { "64" };
            for (round, t) in times.iter().enumerate() {
                println!("TIME,{leg},{m},{k},{MAX_N},{rows},{round},{t}");
            }
            s.release(p)?;
        }
        Ok(())
    })?;
    println!("PASS time reverse={reverse}");
    Ok(())
}
