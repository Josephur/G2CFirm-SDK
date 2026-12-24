// SPDX-License-Identifier: MIT OR Apache-2.0
use super::cases::{Data, ROWS, Result, Walk, fp8, listed, padded, walks};
use g2cf_exec::{
    packets::dag::{Node, Operation},
    runtime::dag::{DagConfig, DagSession, PreparedDag, ResidentBuffer},
};
use g2cf_mme_desc::Gemm;

const PAD: usize = 4096;
const CHUNK: usize = 64 << 20;

/// K and N of BF16 products whose B fits in SRAM, up to 34 MiB.
const SRAM_SHAPES: [(usize, usize); 17] = [
    (128, 384),
    (128, 131072),
    (640, 896),
    (1024, 1536),
    (1024, 16384),
    (1152, 128),
    (1536, 6144),
    (3840, 2176),
    (4096, 4096),
    (6656, 2560),
    (8192, 2048),
    (8320, 1024),
    (8704, 2048),
    (16384, 1024),
    (19968, 640),
    (19968, 896),
    (32768, 512),
];
const SRAM_BYTES: u64 = 46 << 20;

/// K and N for the heights that the other series leave out.
const HEIGHT_SHAPES: [(usize, usize); 6] = [
    (1152, 640),
    (1536, 6144),
    (2560, 2560),
    (3840, 2048),
    (4096, 3840),
    (8192, 1536),
];

/// Buffers of the product under test and of its padded control.
struct Side {
    k: usize,
    n: usize,
    biases: Option<[u8; 2]>,
    a: ResidentBuffer,
    b: ResidentBuffer,
    c: ResidentBuffer,
}

impl Side {
    fn at(&self) -> [u64; 3] {
        // Bases on a 128-byte line that is not a 256-byte boundary.
        [
            self.a.address() + 128,
            self.b.address() + 128,
            self.c.address() + PAD as u64 + 128,
        ]
    }
    /// Expected output with 4 KiB of pattern before and after it.
    fn guarded(&self, c: &[u8]) -> Vec<u8> {
        let head = (0..PAD + 128).map(|i| (i * 37 + 11) as u8);
        let tail = (0..PAD).map(|i| (i * 53 + 29) as u8);
        let mut v: Vec<u8> = head.collect();
        v.extend_from_slice(c);
        v.extend(tail);
        v
    }
    fn inputs(&self, s: &mut DagSession, d: &Data, rows: usize, check: bool) -> Result<()> {
        // Always the bytes of bias 7. Another bias scales the output.
        let pack = |v: Vec<u8>| self.biases.map_or(v.clone(), |_| fp8(&v, 7));
        let size = if self.biases.is_some() { 1 } else { 2 };
        let a = pack(d.a(rows, self.k));
        let step = CHUNK / (2 * self.k);
        for (buf, at, bytes) in
            std::iter::once((self.a, 0, a)).chain((0..self.n).step_by(step).map(|j| {
                let part = d.b(j, step.min(self.n - j), self.k);
                (self.b, size * j * self.k, pack(part))
            }))
        {
            let at = at as u64 + 128;
            if !check {
                s.upload_range(buf, at, &bytes)?;
            }
            if s.download_range(buf, at, bytes.len() as u64)? != bytes {
                return Err(format!("input readback differs, after run {check}").into());
            }
        }
        Ok(())
    }
}

fn prepare(s: &mut DagSession, g: Gemm, mixed: bool) -> Result<PreparedDag> {
    let node = || {
        vec![Node {
            op: Operation::Gemm(g),
            after: vec![],
        }]
    };
    let p = if mixed {
        s.prepare_tiled_mixed_pipeline(|_| Ok(node()))?
    } else {
        s.prepare_tiled_windows(|_| Ok(node()))?
    };
    s.verify_program(&p)?;
    // One completion per list of up to 64 tiles on the packed path.
    if !mixed && p.increments() != g.tile_count().div_ceil(64) {
        return Err(format!("{} credits for {} tiles", p.increments(), g.tile_count()).into());
    }
    Ok(p)
}

fn call(s: &mut DagSession, side: &Side, p: &PreparedDag, g: &Gemm, want: &[u8]) -> Result<u128> {
    let mut poison = want.to_vec();
    let active = PAD + 128..want.len() - PAD;
    poison[active].iter_mut().for_each(|x| *x = !*x);
    s.upload_range(side.c, 0, &poison)?;
    let r = s.run(p)?;
    if r.compute_increments != p.increments()
        || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (0, 0, g.tile_count())
    {
        return Err("unexpected completion or descriptor count".into());
    }
    let got = s.download_range(side.c, 0, want.len() as u64)?;
    if got != want {
        let bad = got.iter().zip(want).position(|(x, y)| x != y);
        let element = bad.map(|i| (i as i64 - PAD as i64 - 128).div_euclid(2));
        return Err(format!("{g:?}: first bad output element {element:?}").into());
    }
    Ok(r.submit_to_drain.as_nanos())
}

pub fn run(mode: &str, biases: Option<[u8; 2]>) -> Result<()> {
    let fp8 = biases.is_some();
    let timed = matches!(mode, "forward" | "reverse");
    let mut shapes: Vec<(usize, usize)> = match mode {
        "pilot" => vec![(1536, 256), (3840, 4096), (4096, 3840)],
        "tails" => [128, 1024, 1152, 2048, 2176, 3968]
            .into_iter()
            .flat_map(|k| {
                (128..=2560)
                    .step_by(128)
                    .chain([4096 + 128, 4096 + 896])
                    .map(move |n| (k, n))
            })
            .collect(),
        "listed" => listed(fp8).0.to_vec(),
        "wide" => listed(fp8).1.to_vec(),
        "sram" => SRAM_SHAPES.to_vec(),
        "sram-a" => listed(fp8).0.to_vec(),
        "heights" => HEIGHT_SHAPES.to_vec(),
        // Every K above 4096, each with a different N.
        "reductions" => (33..=256).map(|i| (128 * i, 128 * (1 + i % 7))).collect(),
        // Without padding there is nothing to compare.
        _ => [listed(fp8).0, listed(fp8).1]
            .concat()
            .into_iter()
            .filter(|&(k, n)| padded(k, n) != (k, n))
            .collect(),
    };
    if mode == "reverse" {
        shapes.reverse();
    }
    let heights: Vec<usize> = match mode {
        "sram" => (1..=16).chain([33, 64, 100, 128, 200, 256]).collect(),
        // Only panels of these heights read A from SRAM.
        "sram-a" => vec![256, 512, 1024],
        "heights" => (17..=127).chain([129, 255, 768, 1024]).collect(),
        "reductions" => vec![1, 16, 100, 128, 256, 512],
        "tails" if fp8 => vec![1, 2, 7, 16, 33, 100, 128, 200, 256, 512],
        "tails" => vec![1, 2, 7, 16, 128, 256, 512],
        "forward" | "reverse" if fp8 => vec![1, 8, 16, 128, 256, 512],
        "forward" | "reverse" => vec![1, 8, 16, 512],
        _ => (1..=16).chain([128, 256, 512]).collect(),
    };
    let mut s = DagSession::open(DagConfig {
        hbm_bytes: 6 << 30,
        shared_bytes: 64 << 20,
    })?;
    let result = sweep(&mut s, mode, timed, biases, &shapes, &heights);
    s.close()?;
    result?;
    println!("PASS mode={mode}");
    Ok(())
}

fn sweep(
    s: &mut DagSession,
    mode: &str,
    timed: bool,
    biases: Option<[u8; 2]>,
    shapes: &[(usize, usize)],
    heights: &[usize],
) -> Result<()> {
    let fp8 = biases.is_some();
    // Rows of A and C in every buffer.
    let rows = *heights.iter().max().unwrap().max(&ROWS);
    let largest = |f: &dyn Fn(usize, usize) -> usize| {
        let sizes = shapes.iter().map(|&(k, n)| {
            let (kk, nn) = padded(k, n);
            f(kk, nn)
        });
        (2 * sizes.max().unwrap() + 3 * PAD).next_multiple_of(PAD) as u64
    };
    let sizes = [
        largest(&|k, _| rows * k),
        largest(&|k, n| k * n),
        largest(&|_, n| rows * n),
    ];
    let mut buffers = vec![];
    for _ in 0..2 {
        for bytes in sizes {
            buffers.push(s.alloc_hbm_aligned(bytes, PAD as u64)?);
        }
    }
    let sram = match mode {
        "sram" if fp8 => return Err("FP8-143 B stays in HBM".into()),
        "sram" | "sram-a" => Some(s.alloc_sram_aligned(SRAM_BYTES, PAD as u64)?),
        _ => None,
    };
    let (mut calls, mut values) = (0, 0);
    for (index, &(k, n)) in shapes.iter().enumerate() {
        let d = Data::with_rows(rows, k, n, 0x9e37 + index as u32);
        let (kk, nn) = padded(k, n);
        let biases = biases.map(|b| match mode {
            "tails" if index % 8 == 7 => [11; 2],
            _ => b,
        });
        let up = biases.map_or(0, |[a, b]| 14 - i32::from(a) - i32::from(b));
        let side = |k, n, b: &[ResidentBuffer]| Side {
            k,
            n,
            biases,
            a: b[0],
            b: b[1],
            c: b[2],
        };
        let mut sides = vec![side(k, n, &buffers[..3]), side(kk, nn, &buffers[3..])];
        let mut full = vec![d.scaled_c(rows, n, up), d.scaled_c(rows, nn, up)];
        if let Some(x) = sram {
            // The same product with A or B in SRAM. The rest is shared.
            sides.push(match mode {
                "sram-a" => side(k, n, &[x, buffers[1], buffers[2]]),
                _ => side(k, n, &[buffers[0], x, buffers[2]]),
            });
            full.push(full[0].clone());
        }
        for x in &sides {
            x.inputs(s, &d, rows, false)?;
        }
        for &m in heights {
            // Three heights are enough for the slow calls with 262144 columns.
            if timed && fp8 && n == 262144 && matches!(m, 8 | 128 | 256) {
                continue;
            }
            // (side, walk, mixed policy)
            let mut arms: Vec<(usize, Walk, bool)> = vec![];
            if timed {
                let best = match m {
                    512 => Walk::Panel(512, 8192),
                    128 | 256 => Walk::Tall,
                    _ if n >= 2048 && m.div_ceil(2) * kk / if fp8 { 128 } else { 64 } <= 2176 => {
                        Walk::Repeated(32768)
                    }
                    _ => Walk::Long,
                };
                arms.extend([(1, best, false), (0, best, false)]);
                if matches!(best, Walk::Repeated(_)) {
                    arms.push((0, Walk::Long, false));
                }
            } else {
                for w in walks(m, fp8) {
                    arms.push((0, w, false));
                }
                arms.push((1, walks(m, fp8)[0], false));
                if matches!(m, 1 | 16) {
                    arms.push((0, Walk::Long, true));
                }
                if sram.is_some() {
                    let all = [Walk::Long, Walk::Repeated(2048), Walk::Repeated(32768)];
                    for w in if mode == "sram" {
                        all.to_vec()
                    } else {
                        let panels = walks(1024, fp8);
                        panels.into_iter().filter(|w| w.height() <= m).collect()
                    } {
                        arms.push((2, w, false));
                        // Taller products need the stock tiled windows.
                        if m <= 256 {
                            arms.push((2, w, true));
                        }
                    }
                }
            }
            let want: Vec<_> = sides
                .iter()
                .zip(&full)
                .map(|(x, c)| x.guarded(&c[..2 * m * x.n]))
                .collect();
            let mut programs = vec![];
            for (i, walk, mixed) in arms {
                let x = &sides[i];
                if let Some(g) = walk.plan([m, x.k, x.n], x.at(), biases)? {
                    programs.push((i, walk, mixed, g, prepare(s, g, mixed)?));
                }
            }
            for round in 0..if timed { 12 } else { 1 } {
                let len = programs.len();
                for pos in 0..len {
                    // Rotate, then reverse on odd rounds and in the other process.
                    let turn = (pos + round / 2) % len;
                    let flip = (round % 2 == 1) != (mode == "reverse");
                    let (i, walk, mixed, g, p) =
                        &programs[if flip { len - 1 - turn } else { turn }];
                    let ns = call(s, &sides[*i], p, g, &want[*i])?;
                    calls += 1;
                    values += m * sides[*i].n;
                    println!(
                        "ROW {mode} {m} {k} {n} {} {walk:?} {} {round} {pos} {} {} {ns}",
                        ["exact", "padded", "sram"][*i],
                        if *mixed { "mixed" } else { "windows" },
                        g.tile_count(),
                        p.increments(),
                    );
                }
            }
            for (.., p) in programs {
                s.verify_program(&p)?;
                s.release(p)?;
            }
        }
        for x in &sides {
            x.inputs(s, &d, rows, true)?;
        }
    }
    println!("CHECKED mode={mode} calls={calls} values={values}");
    Ok(())
}
