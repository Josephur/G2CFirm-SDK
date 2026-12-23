// SPDX-License-Identifier: MIT OR Apache-2.0
//! Check both directions of an FP32 producer/consumer chain, including the
//! 32-slot virtual synchronization wrap and 64-work-descriptor list boundary.
use super::panels::{PAD, Result};
use g2cf_exec::{
    arena::{Arena, Span},
    kernel::Kernel,
    packets::{
        PacketError,
        dag::{Dag, Node, Operation},
    },
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer, StagedKernel},
    tpc::{
        Authenticated, Cache, Element, IndexSpace, KERNEL_BYTES, KernelSpec, Launch, Operand,
        Tensor,
    },
};
use g2cf_mme_desc::{BLayout, DenseF32Batch, Fp32Matrix};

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
        let [cols, rows, batch, _, _] = g.grid;
        if !matches!(rows, 64 | 128)
            || !(1..=256).contains(&batch)
            || g.base != [0; 5]
            || !matches!(cols, 1 | 2)
            || g.grid != [cols, rows, batch, 1, 1]
            || !s.is_empty()
            || t.len() != 3
        {
            return Err(PacketError::Job);
        }
        for x in t {
            if *x != Tensor::dense(x.buffer, &[64 * cols, rows, batch])? {
                return Err(PacketError::Job);
            }
        }
        Ok(())
    },
};

#[derive(Clone, Copy)]
pub(super) struct Chain {
    pub(super) width: usize,
    pub(super) count: usize,
    pub(super) depth: usize,
}

impl Chain {
    fn words(self) -> usize {
        self.count * self.width * self.width
    }

    fn pitch(self) -> usize {
        2 * PAD + 4 * self.words()
    }

    fn slots(self) -> usize {
        4 + 2 * self.depth
    }

    pub(super) fn space(self) -> u64 {
        (self.slots() * self.pitch()) as u64
    }

    fn grid(self) -> IndexSpace {
        let w = self.width as u32;
        let c = self.count as u32;
        IndexSpace {
            base: [0; 5],
            grid: [w / 64, w, c, 1, 1],
            box_size: [w / 64, w, c.div_ceil(24), 1, 1],
            first_tpc: 0,
        }
    }

    fn spans(self, buf: Span) -> Result<Vec<Span>> {
        (0..self.slots())
            .map(|i| Ok(buf.subspan((i * self.pitch() + PAD) as u64, (self.words() * 4) as u64)?))
            .collect()
    }

    /// The operations in order, before any data edge.
    fn nodes(
        self,
        spans: &[Span],
        launch: impl Fn(&[Tensor]) -> Result<Launch>,
    ) -> Result<Vec<Node>> {
        let w = self.width as u32;
        let count = self.count as u32;
        let tensor = |i: usize| Tensor::dense(spans[i], &[w, w, count]);
        let mat = |i: usize| Fp32Matrix::new(spans[i].address(), spans[i].bytes(), w);
        let mut nodes = vec![];
        let mut previous = 0;
        for step in 0..=self.depth {
            let i = 3 + 2 * step;
            let l = launch(&[tensor(previous)?, tensor(1)?, tensor(i)?])?;
            nodes.push(Node {
                op: Operation::Tpc(l),
                after: vec![],
            });
            if step == self.depth {
                break;
            }
            let binder = if step % 2 == 1 {
                DenseF32Batch::transposed_a
            } else {
                DenseF32Batch::new
            };
            let layout = if (step / 2) % 2 == 0 {
                BLayout::Kn
            } else {
                BLayout::Nk
            };
            let plan = binder(count, [w; 3], layout, mat(i), mat(2), mat(i + 1))?;
            nodes.push(Node {
                op: Operation::DenseF32(plan),
                after: vec![],
            });
            previous = i + 1;
        }
        Ok(nodes)
    }

    /// The same operations on placeholder addresses, without a session.
    pub(super) fn offline_nodes(self, auth: &Authenticated<'_>) -> Result<Vec<Node>> {
        let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 256 << 20)?;
        let code = hbm.persistent(KERNEL_BYTES, KERNEL_BYTES)?;
        let buf = hbm.persistent(self.space(), PAD as u64)?;
        let nodes = self.nodes(&self.spans(buf)?, |tensors| {
            let owned = [buf, code];
            Ok(auth.launch(&owned, code, tensors, &[], self.grid(), Cache::Prefetch)?)
        })?;
        Ok(Dag::with_tiled_dependencies(nodes, &[buf])?)
    }

    pub(super) fn bind(
        self,
        s: &mut DagSession,
        buf: ResidentBuffer,
        staged: StagedKernel,
        auth: &Authenticated<'_>,
    ) -> Result<PreparedDag> {
        let spans = self.spans(buf.span())?;
        let p = s.prepare_tiled_windows(|b| {
            let nodes = self.nodes(&spans, |tensors| {
                b.tpc_launch(staged, auth, tensors, &[], self.grid(), Cache::Prefetch)
            })?;
            let nodes = b.with_tiled_dependencies(nodes)?;
            if !nodes[0].after.is_empty()
                || nodes
                    .iter()
                    .enumerate()
                    .skip(1)
                    .any(|(i, n)| n.after != [i - 1])
            {
                return Err("missing sequential producer".into());
            }
            Ok(nodes)
        })?;
        s.verify_program(&p)?;
        if (self.depth == 65 && (p.increments() != 3 || p.tpc_train_lengths() != [64, 2]))
            || (self.depth < 64
                && (p.increments() != 1 || p.tpc_train_lengths() != [self.depth as u8 + 1]))
        {
            return Err("unexpected mixed cut".into());
        }
        Ok(p)
    }

    // Inputs and intermediate values stay on the same exactly representable
    // grid. B rotates columns one way for Kn, the other for Nk. Odd products
    // consume a transposed input, including products near the list boundary.
    fn visit(
        self,
        seed: usize,
        mut consume: impl FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<()> {
        let w = self.width;
        let n = self.words();
        let mut x = (0..n)
            .map(|i| {
                f32::from_bits(0x3f80_0000 | (((i + seed * 12345) * 40507) as u32 & 0x3f_ffff))
            })
            .collect::<Vec<_>>();
        let residual = (0..n)
            .map(|i| ((1 + (i * 23 + seed * 19) % 251) as f32) / 8388608.0)
            .collect::<Vec<_>>();
        let mut perm = vec![0.0; n];
        let shift = |h: usize| (h * 11 + seed * 7 + 3) % w;
        for h in 0..self.count {
            for j in 0..w {
                perm[(h * w + (j + shift(h)) % w) * w + j] = 1.0;
            }
        }
        consume(0, &x)?;
        consume(1, &residual)?;
        consume(2, &perm)?;
        let mut y = vec![0.0; n];
        for step in 0..=self.depth {
            for (a, b) in x.iter_mut().zip(&residual) {
                *a += *b;
            }
            consume(3 + step * 2, &x)?;
            if step == self.depth {
                break;
            }
            for h in 0..self.count {
                let offset = h * w * w;
                let delta = if (step / 2) % 2 == 0 {
                    shift(h)
                } else {
                    w - shift(h)
                };
                for i in 0..w {
                    for j in 0..w {
                        let z = (j + delta) % w;
                        y[offset + i * w + j] =
                            x[offset + if step % 2 == 1 { z * w + i } else { i * w + z }];
                    }
                }
            }
            std::mem::swap(&mut x, &mut y);
            consume(4 + step * 2, &x)?;
        }
        Ok(())
    }

    pub(super) fn trial(
        self,
        s: &mut DagSession,
        buf: ResidentBuffer,
        p: &PreparedDag,
        seed: usize,
    ) -> Result<()> {
        let image = |i: usize, data: &[f32]| {
            let mut bytes = vec![0; self.pitch()];
            for (j, c) in bytes.chunks_exact_mut(4).enumerate() {
                let idx = (i * self.pitch() / 4 + j) as u32;
                let v = if j >= PAD / 4 && j < PAD / 4 + self.words() {
                    data[j - PAD / 4].to_bits()
                } else {
                    idx.wrapping_mul(0x9e37_79b9) ^ seed as u32
                };
                c.copy_from_slice(&v.to_le_bytes());
            }
            bytes
        };
        self.visit(seed, |i, data| {
            let mut bytes = image(i, data);
            if i >= 3 {
                for v in &mut bytes[PAD..self.pitch() - PAD] {
                    *v = !*v;
                }
            }
            let off = (i * self.pitch()) as u64;
            s.upload_range(buf, off, &bytes)?;
            if s.download_range(buf, off, bytes.len() as u64)? != bytes {
                return Err(format!("bad upload for stack {i}").into());
            }
            Ok(())
        })?;
        let prev = s.completions();
        let r = s.run(p)?;
        if r.compute_increments != p.increments()
            || r.sobs[..2] != p.counters()
            || r.sobs[2..] != [0; 6]
            || s.completions() != [prev[0] + u64::from(p.increments()), prev[1], prev[2]]
            || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (0, 0, self.depth as u32)
        {
            return Err("mixed completion mismatch".into());
        }
        self.visit(seed, |i, data| {
            let bytes = image(i, data);
            let got = s.download_range(buf, (i * self.pitch()) as u64, bytes.len() as u64)?;
            if got != bytes {
                let j = got
                    .iter()
                    .zip(&bytes)
                    .position(|(x, y)| x != y)
                    .unwrap_or(got.len().min(bytes.len()))
                    & !3;
                return Err(format!(
                    "stack {i} byte {j} got {:02x?} expected {:02x?}",
                    got.get(j..j + 4),
                    bytes.get(j..j + 4)
                )
                .into());
            }
            Ok(())
        })?;
        println!(
            "ROW {} {} {} {} {} {} {:?}",
            self.width,
            self.count,
            self.depth,
            seed,
            p.increments(),
            p.command_pages(),
            p.tpc_train_lengths()
        );
        Ok(())
    }
}

/// Only the reviewed three-tensor code is accepted.
pub fn authenticate(text: &[u8]) -> Result<Authenticated<'_>> {
    Ok(ADD.authenticate(Kernel::binary(text)?)?)
}

pub fn offline() -> Result<()> {
    let mut checked = 0;
    for w in [64, 128] {
        let c = Chain {
            count: 2,
            width: w,
            depth: 4,
        };
        let mut stacks = vec![];
        c.visit(1, |_, x| {
            stacks.push(x.to_vec());
            Ok(())
        })?;
        assert_eq!(stacks.len(), c.slots());
        let mut tensors = vec![];
        for i in 0..3 {
            let v = Arena::hbm(
                0x1001_6000_0000_0000 + i * 0x1000_0000,
                c.words() as u64 * 4,
            )?
            .persistent(c.words() as u64 * 4, 128)?;
            tensors.push(Tensor::dense(v, &[w as u32, w as u32, 2])?);
        }
        (ADD.validate)(&tensors, &[], &c.grid())?;
        let mut bad = c.grid();
        bad.grid[0] += 1;
        assert!((ADD.validate)(&tensors, &[], &bad).is_err());
        for step in 0..c.depth {
            let a = &stacks[3 + 2 * step];
            let b = &stacks[2];
            let z = &stacks[4 + 2 * step];
            for h in 0..c.count {
                let base = h * w * w;
                for i in 0..w {
                    for j in 0..w {
                        let sum: f32 = (0..w)
                            .map(|k| {
                                let ai = base + if step % 2 == 0 { i * w + k } else { k * w + i };
                                let bi = base + if step < 2 { k * w + j } else { j * w + k };
                                a[ai] * b[bi]
                            })
                            .sum();
                        assert_eq!(sum, z[base + i * w + j]);
                        checked += 1;
                    }
                }
            }
        }
    }
    println!("PASS mixed oracle {checked} values");
    Ok(())
}

pub fn run(
    s: &mut DagSession,
    auth: &Authenticated<'_>,
    pilot: bool,
    mut mark: impl FnMut(String) -> Result<()>,
) -> Result<()> {
    let k = s.stage_kernel(auth)?;
    let sets = if pilot {
        vec![(64, 5, 4)]
    } else {
        vec![
            (64, 1, 65),
            (64, 9, 65),
            (128, 5, 4),
            (64, 48, 4),
            (128, 48, 4),
            (64, 96, 4),
            (128, 192, 2),
        ]
    };
    let cases = sets
        .into_iter()
        .map(|(width, count, depth)| Chain {
            width,
            count,
            depth,
        })
        .collect::<Vec<_>>();
    let buf = s.alloc_hbm_aligned(cases.iter().map(|v| v.space()).max().unwrap(), PAD as u64)?;
    let mut calls = 0;
    let mut values = 0;
    for c in cases {
        let pages = s.free_command_pages();
        let p = c.bind(s, buf, k, auth)?;
        for seed in 0..if pilot { 2 } else { 16 } {
            mark(format!(
                "Checking {} FP32 stacks, depth {}, pass {}",
                c.count,
                c.depth,
                seed + 1
            ))?;
            c.trial(s, buf, &p, seed)?;
            calls += 1;
            values += c.words() * (c.slots() - 3);
        }
        s.verify_program(&p)?;
        s.release(p)?;
        if s.free_command_pages() != pages {
            return Err("retained program pages".into());
        }
    }
    let mode = if pilot { "chain-pilot" } else { "chain" };
    println!("CHECKED mode={mode} calls={calls} values={values}");
    Ok(())
}
