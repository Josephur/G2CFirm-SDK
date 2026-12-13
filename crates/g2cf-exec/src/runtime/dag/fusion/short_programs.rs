// SPDX-License-Identifier: MIT OR Apache-2.0
//! Generic matched qualification driver comparing `prepare_short_programs`
//! against `prepare_long_runs` on the exact same list policy: dense BF16,
//! FP32 (`Kn`/`Nk`), mixed-descriptor runs (varying dtypes, layouts, and row
//! tails inside one list), multi-list barrier-separated runs, and multi-tile
//! products (including `>64`-tile fallback), forward and reverse, with complete
//! output, guard, counter, marker, and worker checks.
use super::*;
use crate::packets::dag::WorkKind;
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix};

const MAX_LONG: usize = 64;
const ROWS: usize = MAX_LONG + 2;
const POISON: u8 = 0xa5;

fn bf16_bytes(val: usize) -> [u8; 2] {
    bits(val).to_le_bytes()
}

fn fp32_bytes(val: usize) -> [u8; 4] {
    (val as f32).to_le_bytes()
}

#[derive(Clone, Copy, Debug)]
enum DenseCase {
    Bf16(usize),
    Fp32 {
        count: usize,
        layout: BLayout,
    },
    /// Alternates BF16 64x64x64, BF16 17x64x64 (odd row tail), FP32 Kn 32x64x64,
    /// and FP32 Nk 32x64x64 inside a single MatrixRun list.
    Mixed(usize),
    /// Two back-to-back 16-WD BF16 MatrixRuns separated by a second TPC add
    /// node, verifying WD 0 of the second list reloads all 182 registers.
    TwoLists,
}

impl DenseCase {
    fn mme_wds(self) -> usize {
        match self {
            Self::Bf16(n) | Self::Fp32 { count: n, .. } | Self::Mixed(n) => n,
            Self::TwoLists => 32,
        }
    }

    fn expected_widths(self) -> Vec<usize> {
        match self {
            Self::Bf16(n) | Self::Fp32 { count: n, .. } | Self::Mixed(n) => vec![n],
            Self::TwoLists => vec![16, 16],
        }
    }

    fn workers(self) -> usize {
        match self {
            Self::Bf16(_) | Self::Fp32 { .. } | Self::Mixed(_) => 2 + 24,
            Self::TwoLists => 2 * (2 + 24),
        }
    }

    fn graph(
        self,
        row: impl Fn(usize) -> Result<Span>,
        add: impl Fn(usize, usize, usize, bool) -> Result<Operation>,
        bank_kn: Span,
        bank_nk: Span,
    ) -> Result<Vec<Node>> {
        let mut nodes = vec![Node {
            op: add(0, 1, 1, true)?,
            after: vec![],
        }];
        match self {
            Self::Bf16(n) => {
                for j in 0..n {
                    let op = Operation::Gemm(Gemm::contiguous(
                        64,
                        64,
                        64,
                        Input::Bf16,
                        row(1)?.address(),
                        bank_kn.subspan((j * 8192) as u64, 8192)?.address(),
                        row(j + 2)?.address(),
                    )?);
                    nodes.push(Node { op, after: vec![0] });
                }
            }
            Self::Fp32 { count, layout } => {
                let bank = if layout == BLayout::Kn {
                    bank_kn
                } else {
                    bank_nk
                };
                let a_span = row(1)?.subspan(0, 4096)?;
                let a = Bf16Matrix::new(a_span.address(), 4096, 64);
                for j in 0..count {
                    let b_span = bank.subspan((j * 8192) as u64, 8192)?;
                    let b_mat = Bf16Matrix::new(b_span.address(), 8192, 64);
                    let c_mat = Fp32Matrix::new(row(j + 2)?.address(), 8192, 64);
                    let op = Operation::Fp32(Fp32Gemm::new(32, 64, 64, layout, a, b_mat, c_mat)?);
                    nodes.push(Node { op, after: vec![0] });
                }
            }
            Self::Mixed(n) => {
                for j in 0..n {
                    let op = match j % 4 {
                        0 => Operation::Gemm(Gemm::contiguous(
                            64,
                            64,
                            64,
                            Input::Bf16,
                            row(1)?.address(),
                            bank_kn.subspan((j * 8192) as u64, 8192)?.address(),
                            row(j + 2)?.address(),
                        )?),
                        1 => {
                            // Odd 17-row BF16 tail; bytes beyond 17*64*2 stay poisoned 0xa5.
                            let a_sub = row(1)?.subspan(0, 17 * 64 * 2)?;
                            let c_sub = row(j + 2)?.subspan(0, 17 * 64 * 2)?;
                            Operation::Gemm(Gemm::contiguous(
                                17,
                                64,
                                64,
                                Input::Bf16,
                                a_sub.address(),
                                bank_kn.subspan((j * 8192) as u64, 8192)?.address(),
                                c_sub.address(),
                            )?)
                        }
                        2 => {
                            let a_span = row(1)?.subspan(0, 4096)?;
                            let b_span = bank_kn.subspan((j * 8192) as u64, 8192)?;
                            Operation::Fp32(Fp32Gemm::new(
                                32,
                                64,
                                64,
                                BLayout::Kn,
                                Bf16Matrix::new(a_span.address(), 4096, 64),
                                Bf16Matrix::new(b_span.address(), 8192, 64),
                                Fp32Matrix::new(row(j + 2)?.address(), 8192, 64),
                            )?)
                        }
                        _ => {
                            let a_span = row(1)?.subspan(0, 4096)?;
                            let b_span = bank_nk.subspan((j * 8192) as u64, 8192)?;
                            Operation::Fp32(Fp32Gemm::new(
                                32,
                                64,
                                64,
                                BLayout::Nk,
                                Bf16Matrix::new(a_span.address(), 4096, 64),
                                Bf16Matrix::new(b_span.address(), 8192, 64),
                                Fp32Matrix::new(row(j + 2)?.address(), 8192, 64),
                            )?)
                        }
                    };
                    nodes.push(Node { op, after: vec![0] });
                }
            }
            Self::TwoLists => {
                // List 1: 16 BF16 GEMMs reading row 1 -> writing rows 2..18.
                for j in 0..16 {
                    let op = Operation::Gemm(Gemm::contiguous(
                        64,
                        64,
                        64,
                        Input::Bf16,
                        row(1)?.address(),
                        bank_kn.subspan((j * 8192) as u64, 8192)?.address(),
                        row(j + 2)?.address(),
                    )?);
                    nodes.push(Node { op, after: vec![0] });
                }
                // Intervening TPC add node (node 17): row 2 + 2 -> row 18.
                nodes.push(Node {
                    op: add(2, 18, 2, false)?,
                    // A single data edge lets the planner overlap the add
                    // with part of the first run. Require the entire first
                    // list in both arms of this barrier-isolation control.
                    after: (1..=16).collect(),
                });
                // List 2: 16 BF16 GEMMs reading row 18 -> writing rows 19..35.
                for j in 0..16 {
                    let op = Operation::Gemm(Gemm::contiguous(
                        64,
                        64,
                        64,
                        Input::Bf16,
                        row(18)?.address(),
                        bank_kn.subspan(((j + 16) * 8192) as u64, 8192)?.address(),
                        row(j + 19)?.address(),
                    )?);
                    nodes.push(Node {
                        op,
                        after: vec![17],
                    });
                }
            }
        }
        Ok(nodes)
    }

    fn trial(self, seed: usize) -> (Vec<u8>, Vec<u8>) {
        let mut expected = vec![POISON; ROWS * PITCH];
        let value = |j: usize| 1 + (seed * 7 + j * 13 + j / 64 * 3) % 83;
        let put_bf16 = |buf: &mut [u8], row: usize, j: usize, v: [u8; 2]| {
            let off = row * PITCH + GUARD + 2 * j;
            buf[off..off + 2].copy_from_slice(&v);
        };
        let put_fp32 = |buf: &mut [u8], row: usize, j: usize, v: [u8; 4]| {
            let off = row * PITCH + GUARD + 4 * j;
            buf[off..off + 4].copy_from_slice(&v);
        };
        for j in 0..WORDS {
            put_bf16(&mut expected, 0, j, bf16_bytes(value(j)));
            put_bf16(&mut expected, 1, j, bf16_bytes(value(j) + 1));
        }
        match self {
            Self::Bf16(n) => {
                for j in 0..WORDS {
                    for r in 0..n {
                        let source = j / 64 * 64 + (j + r + 1) % 64;
                        put_bf16(&mut expected, r + 2, j, bf16_bytes(value(source) + 1));
                    }
                }
            }
            Self::Fp32 { count, .. } => {
                for j in 0..(32 * 64) {
                    for r in 0..count {
                        let source = j / 64 * 64 + (j + r + 1) % 64;
                        put_fp32(&mut expected, r + 2, j, fp32_bytes(value(source) + 1));
                    }
                }
            }
            Self::Mixed(n) => {
                for r in 0..n {
                    match r % 4 {
                        0 => {
                            for j in 0..WORDS {
                                let source = j / 64 * 64 + (j + r + 1) % 64;
                                put_bf16(&mut expected, r + 2, j, bf16_bytes(value(source) + 1));
                            }
                        }
                        1 => {
                            // Only 17 rows (17 * 64 elements) are written; remainder stays POISON.
                            for j in 0..(17 * 64) {
                                let source = j / 64 * 64 + (j + r + 1) % 64;
                                put_bf16(&mut expected, r + 2, j, bf16_bytes(value(source) + 1));
                            }
                        }
                        _ => {
                            for j in 0..(32 * 64) {
                                let source = j / 64 * 64 + (j + r + 1) % 64;
                                put_fp32(&mut expected, r + 2, j, fp32_bytes(value(source) + 1));
                            }
                        }
                    }
                }
            }
            Self::TwoLists => {
                for j in 0..WORDS {
                    for r in 0..16 {
                        let source = j / 64 * 64 + (j + r + 1) % 64;
                        put_bf16(&mut expected, r + 2, j, bf16_bytes(value(source) + 1));
                    }
                    // Row 18 = row 2 + 2
                    let row2_src = j / 64 * 64 + (j + 1) % 64;
                    let row18_val = value(row2_src) + 3;
                    put_bf16(&mut expected, 18, j, bf16_bytes(row18_val));
                }
                for j in 0..WORDS {
                    for r in 0..16 {
                        let shift = r + 16 + 1;
                        let col18 = j / 64 * 64 + (j + shift) % 64;
                        let row2_src = col18 / 64 * 64 + (col18 + 1) % 64;
                        put_bf16(&mut expected, r + 19, j, bf16_bytes(value(row2_src) + 3));
                    }
                }
            }
        }
        let mut input = expected.clone();
        input[PITCH..].fill(POISON);
        (input, expected)
    }

    fn compare(
        self,
        s: &mut DagSession,
        f: &Fixture<'_>,
        bank_kn: ResidentBuffer,
        bank_nk: ResidentBuffer,
        timed: bool,
        reverse: bool,
    ) -> Result<()> {
        let bind = |b: &DagBinder<'_>| {
            self.graph(
                |i| f.row(i),
                |src, dst, bias, first| f.add(b, src, dst, bias, first),
                bank_kn.span(),
                bank_nk.span(),
            )
        };
        let mut plans = if reverse {
            [s.prepare_short_programs(bind)?, s.prepare_long_runs(bind)?]
        } else {
            [s.prepare_long_runs(bind)?, s.prepare_short_programs(bind)?]
        };
        if reverse {
            plans.reverse();
        }
        let r0 = plans[0]
            .schedule_report()
            .ok_or("missing long-run schedule")?;
        let r1 = plans[1]
            .schedule_report()
            .ok_or("missing short-program schedule")?;
        let run_widths = r1
            .groups
            .iter()
            .filter(|g| g.kind == WorkKind::MatrixRun)
            .map(|g| g.nodes.len())
            .collect::<Vec<_>>();
        println!(
            "SHORT_DENSE {self:?} widths={run_widths:?} credits={:?} pages={:?} mme_bytes={:?}",
            plans.each_ref().map(PreparedDag::increments),
            plans.each_ref().map(PreparedDag::command_pages),
            [
                plans[0].mme_static_program_bytes()?,
                plans[1].mme_static_program_bytes()?
            ]
        );
        if r0 != r1
            || run_widths != self.expected_widths()
            || plans[0].increments() != plans[1].increments()
            || plans[0].counters() != plans[1].counters()
            || plans[0].independent_pairs() != plans[1].independent_pairs()
            || plans[1].command_pages() > plans[0].command_pages()
        {
            return Err(
                "unexpected dense short-program schedule, counter, or page mismatch".into(),
            );
        }
        let workers = self.workers();
        Comparison {
            labels: ["long-runs", "short-programs"],
            rows: f.rows,
            pitch: PITCH,
            workers: [workers, workers],
            mme_wds: self.mme_wds() as u32,
            timed,
            reverse,
        }
        .run(s, &plans, |step| self.trial(step))?;
        for p in plans {
            s.verify_program(&p)?;
            s.release(p)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
enum MultiTileCase {
    DenseRowBf16 { count: usize },
    DenseRowFp32 { layout: BLayout },
    Strided2dBf16,
    Single64 { fp32: Option<BLayout> },
    Fallback65Bf16,
}

struct MultiTileLayout {
    m: u32,
    n: u32,
    a_stride: u32,
    a_bytes: usize,
    c_elem_bytes: usize,
    c_bytes: usize,
    count: usize,
    tiles_per_product: u32,
    fp32: Option<BLayout>,
    a_off: usize,
    c_offs: Vec<usize>,
    total_bytes: usize,
}

impl MultiTileCase {
    fn layout(self) -> MultiTileLayout {
        let (m, n, a_stride, count, tiles_per_product, fp32) = match self {
            Self::DenseRowBf16 { count } => (2048, 64, 64, count, 32, None),
            Self::DenseRowFp32 { layout } => (2048, 64, 64, 1, 32, Some(layout)),
            Self::Strided2dBf16 => (193, 4096, 128, 1, 16, None),
            Self::Single64 { fp32 } => (1, 65536, 128, 1, 64, fp32),
            Self::Fallback65Bf16 => (1, 66560, 128, 1, 65, None),
        };
        let a_bytes = (m as usize * a_stride as usize) * 2;
        let c_elem_bytes = if fp32.is_some() { 4 } else { 2 };
        let c_bytes = (m as usize * n as usize) * c_elem_bytes;
        let a_off = GUARD;
        let mut cursor = (a_off + a_bytes + GUARD).next_multiple_of(GUARD);
        let mut c_offs = Vec::with_capacity(count);
        for _ in 0..count {
            c_offs.push(cursor);
            cursor = (cursor + c_bytes + GUARD).next_multiple_of(GUARD);
        }
        MultiTileLayout {
            m,
            n,
            a_stride,
            a_bytes,
            c_elem_bytes,
            c_bytes,
            count,
            tiles_per_product,
            fp32,
            a_off,
            c_offs,
            total_bytes: cursor,
        }
    }

    fn total_wds(self) -> u32 {
        let l = self.layout();
        l.count as u32 * l.tiles_per_product
    }

    fn expected_lists(self) -> usize {
        if self.total_wds() <= MAX_LONG as u32 {
            1
        } else {
            self.total_wds() as usize
        }
    }

    fn nodes(self, workspace: Span, bank_kn: Span, bank_nk: Span) -> Result<Vec<Node>> {
        let l = self.layout();
        let a_addr = workspace.address() + l.a_off as u64;
        let mut nodes = Vec::with_capacity(l.count);
        for r in 0..l.count {
            let c_addr = workspace.address() + l.c_offs[r] as u64;
            let op = match l.fp32 {
                None => {
                    let b_addr = bank_kn.address() + (r * 8192) as u64;
                    let g = if l.a_stride == 64 {
                        Gemm::contiguous(l.m, 64, l.n, Input::Bf16, a_addr, b_addr, c_addr)?
                    } else {
                        Gemm::bf16(
                            l.m,
                            64,
                            l.n,
                            Bf16Matrix::new(a_addr, l.a_bytes as u64, l.a_stride),
                            Bf16Matrix::new(b_addr, (64 * l.n as usize * 2) as u64, l.n),
                            Bf16Matrix::new(c_addr, l.c_bytes as u64, l.n),
                        )?
                    };
                    if g.tile_count() != l.tiles_per_product {
                        return Err("unexpected BF16 multi-tile count".into());
                    }
                    Operation::Gemm(g)
                }
                Some(layout) => {
                    let b_span = if layout == BLayout::Kn {
                        bank_kn
                    } else {
                        bank_nk
                    };
                    let b_stride = if layout == BLayout::Kn { l.n } else { 64 };
                    let g = Fp32Gemm::new(
                        l.m,
                        64,
                        l.n,
                        layout,
                        Bf16Matrix::new(a_addr, l.a_bytes as u64, l.a_stride),
                        Bf16Matrix::new(b_span.address(), (64 * l.n as usize * 2) as u64, b_stride),
                        Fp32Matrix::new(c_addr, l.c_bytes as u64, l.n),
                    )?;
                    if g.tile_count() != l.tiles_per_product {
                        return Err("unexpected FP32 multi-tile count".into());
                    }
                    Operation::Fp32(g)
                }
            };
            nodes.push(Node { op, after: vec![] });
        }
        Ok(nodes)
    }

    fn trial(self, seed: usize) -> (Vec<u8>, Vec<u8>) {
        let l = self.layout();
        let mut expected = vec![POISON; l.total_bytes];
        let val = |row: usize, k: usize| 1 + (seed * 11 + row * 5 + k * 13) % 97;
        for row in 0..l.m as usize {
            let row_base = l.a_off + row * l.a_stride as usize * 2;
            for k in 0..64 {
                expected[row_base + 2 * k..row_base + 2 * k + 2]
                    .copy_from_slice(&bf16_bytes(val(row, k)));
            }
        }
        let mut input = expected.clone();
        for (prod, &c_off) in l.c_offs.iter().enumerate() {
            let shift = prod + 1;
            for row in 0..l.m as usize {
                let dst_row = c_off + row * l.n as usize * l.c_elem_bytes;
                for col in 0..l.n as usize {
                    let k = (col + shift) % 64;
                    let v = val(row, k);
                    if l.c_elem_bytes == 4 {
                        let off = dst_row + 4 * col;
                        expected[off..off + 4].copy_from_slice(&fp32_bytes(v));
                    } else {
                        let off = dst_row + 2 * col;
                        expected[off..off + 2].copy_from_slice(&bf16_bytes(v));
                    }
                }
            }
            input[c_off..c_off + l.c_bytes].fill(POISON);
        }
        (input, expected)
    }

    fn compare(
        self,
        s: &mut DagSession,
        workspace: ResidentBuffer,
        bank_kn: Span,
        bank_nk: Span,
        timed: bool,
        reverse: bool,
    ) -> Result<()> {
        let l = self.layout();
        let ws = workspace.subspan(0, l.total_bytes as u64)?;
        let bind = |_: &DagBinder<'_>| self.nodes(ws, bank_kn, bank_nk);
        let mut plans = if reverse {
            [s.prepare_short_programs(bind)?, s.prepare_long_runs(bind)?]
        } else {
            [s.prepare_long_runs(bind)?, s.prepare_short_programs(bind)?]
        };
        if reverse {
            plans.reverse();
        }
        let wds = self.total_wds();
        let lists = self.expected_lists();
        let r0 = plans[0]
            .schedule_report()
            .ok_or("missing multi-tile long-run schedule")?;
        let r1 = plans[1]
            .schedule_report()
            .ok_or("missing multi-tile short-program schedule")?;
        println!(
            "SHORT_MULTI {self:?} wds={wds} credits={:?} pages={:?} mme_bytes={:?}",
            plans.each_ref().map(PreparedDag::increments),
            plans.each_ref().map(PreparedDag::command_pages),
            [
                plans[0].mme_static_program_bytes()?,
                plans[1].mme_static_program_bytes()?
            ]
        );
        let want_kind = if lists == 1 {
            WorkKind::MatrixRun
        } else {
            WorkKind::Matrix
        };
        let pages_ok = if lists == 1 {
            plans[1].command_pages() < plans[0].command_pages()
        } else {
            plans[1].command_pages() == plans[0].command_pages()
        };
        if r0 != r1
            || !r1.order().eq(0..l.count)
            || r1.groups.len() != 1
            || r1.groups[0].kind != want_kind
            || plans[0].increments() != lists as u32
            || plans[1].increments() != lists as u32
            || plans[0].counters() != [0, 0]
            || plans[1].counters() != [0, 0]
            || !pages_ok
        {
            return Err("unexpected multi-tile short-program schedule, counters, or pages".into());
        }
        let ws_len = workspace.bytes() as usize;
        Comparison {
            labels: ["long-runs", "short-programs"],
            rows: workspace,
            pitch: GUARD,
            workers: [2 * lists, 2 * lists],
            mme_wds: wds,
            timed,
            reverse,
        }
        .run(s, &plans, |step| {
            let (mut inp, mut exp) = self.trial(step);
            inp.resize(ws_len, POISON);
            exp.resize(ws_len, POISON);
            (inp, exp)
        })?;
        for p in plans {
            s.verify_program(&p)?;
            s.release(p)?;
        }
        Ok(())
    }
}

fn build_rotation_banks() -> (Vec<u8>, Vec<u8>) {
    let mut kn = vec![0u8; MAX_LONG * 8192];
    let mut nk = vec![0u8; MAX_LONG * 8192];
    let one = bf16_bytes(1);
    for i in 0..MAX_LONG {
        for c in 0..64 {
            let k = (c + i + 1) % 64;
            let pos_kn = i * 8192 + 2 * (k * 64 + c);
            let pos_nk = i * 8192 + 2 * (c * 64 + k);
            kn[pos_kn..pos_kn + 2].copy_from_slice(&one);
            nk[pos_nk..pos_nk + 2].copy_from_slice(&one);
        }
    }
    (kn, nk)
}

fn build_wide_permutation_bank(n: usize, layout: BLayout) -> Vec<u8> {
    let mut buf = vec![0u8; 64 * n * 2];
    let one = bf16_bytes(1);
    for col in 0..n {
        let k = (col + 1) % 64;
        let pos = match layout {
            BLayout::Kn => 2 * (k * n + col),
            BLayout::Nk => 2 * (col * 64 + k),
        };
        buf[pos..pos + 2].copy_from_slice(&one);
    }
    buf
}

/// Matched qualification driver comparing `prepare_short_programs` against
/// `prepare_long_runs` on the exact same list policy, forward or reverse, with
/// complete output, guard, counter, marker, and worker checks.
pub fn short_program_sweep(path: &Path, reverse: bool) -> Result<()> {
    let config = DagConfig {
        hbm_bytes: 64 << 20,
        shared_bytes: 16 << 20,
    };
    sweep(path, config, ROWS, |s, f| {
        let (kn_64_bytes, nk_64_bytes) = build_rotation_banks();
        let bank_kn = s.alloc_hbm(kn_64_bytes.len() as u64)?;
        let bank_nk = s.alloc_hbm(nk_64_bytes.len() as u64)?;
        let b4096_bytes = build_wide_permutation_bank(4096, BLayout::Kn);
        let bank_4096 = s.alloc_hbm(b4096_bytes.len() as u64)?;
        let b64_kn_bytes = build_wide_permutation_bank(65536, BLayout::Kn);
        let bank_64_kn = s.alloc_hbm(b64_kn_bytes.len() as u64)?;
        let b64_nk_bytes = build_wide_permutation_bank(65536, BLayout::Nk);
        let bank_64_nk = s.alloc_hbm(b64_nk_bytes.len() as u64)?;
        let b65_kn_bytes = build_wide_permutation_bank(66560, BLayout::Kn);
        let bank_65_kn = s.alloc_hbm(b65_kn_bytes.len() as u64)?;

        for (buf, bytes, label) in [
            (bank_kn, &kn_64_bytes, "kn_64"),
            (bank_nk, &nk_64_bytes, "nk_64"),
            (bank_4096, &b4096_bytes, "kn_4096"),
            (bank_64_kn, &b64_kn_bytes, "kn_65536"),
            (bank_64_nk, &b64_nk_bytes, "nk_65536"),
            (bank_65_kn, &b65_kn_bytes, "kn_66560"),
        ] {
            s.upload(buf, bytes)?;
            if s.download(buf)? != *bytes {
                return Err(format!("initial {label} weight bank mismatch").into());
            }
        }

        // 1. Dense BF16 single-tile runs across widths 2..=64.
        for n in [2usize, 8, 16, 31, 32, 48, 63, 64] {
            let timed = matches!(n, 16 | 31 | 32 | 64);
            DenseCase::Bf16(n).compare(s, f, bank_kn, bank_nk, timed, reverse)?;
        }

        // 2. Dense FP32 single-tile runs in both Kn and Nk layouts.
        for layout in [BLayout::Kn, BLayout::Nk] {
            for count in [2usize, 32, 64] {
                let timed = matches!(count, 32 | 64);
                DenseCase::Fp32 { count, layout }
                    .compare(s, f, bank_kn, bank_nk, timed, reverse)?;
            }
        }

        // 3. Mixed-descriptor runs (BF16 full + BF16 17-row tail + FP32 Kn + FP32 Nk)
        //    and multi-list barrier-separated runs (no cross-list carry).
        for count in [16usize, 32, 64] {
            DenseCase::Mixed(count).compare(s, f, bank_kn, bank_nk, count >= 32, reverse)?;
        }
        DenseCase::TwoLists.compare(s, f, bank_kn, bank_nk, true, reverse)?;

        // 4. Multi-tile products (dense row, strided 2D with odd tail & padding guards,
        //    64-tile single list, and 65-tile fallback).
        let max_ws = [
            MultiTileCase::DenseRowBf16 { count: 1 },
            MultiTileCase::DenseRowBf16 { count: 2 },
            MultiTileCase::DenseRowFp32 {
                layout: BLayout::Kn,
            },
            MultiTileCase::Strided2dBf16,
            MultiTileCase::Single64 { fp32: None },
            MultiTileCase::Single64 {
                fp32: Some(BLayout::Kn),
            },
            MultiTileCase::Fallback65Bf16,
        ]
        .into_iter()
        .map(|c| c.layout().total_bytes)
        .max()
        .unwrap();
        let workspace = s.alloc_hbm(max_ws as u64)?;

        for (case, b_kn, b_nk, timed) in [
            (
                MultiTileCase::DenseRowBf16 { count: 1 },
                bank_kn.span(),
                bank_nk.span(),
                true,
            ),
            (
                MultiTileCase::DenseRowBf16 { count: 2 },
                bank_kn.span(),
                bank_nk.span(),
                true,
            ),
            (
                MultiTileCase::DenseRowFp32 {
                    layout: BLayout::Kn,
                },
                bank_kn.span(),
                bank_nk.span(),
                true,
            ),
            (
                MultiTileCase::DenseRowFp32 {
                    layout: BLayout::Nk,
                },
                bank_kn.span(),
                bank_nk.span(),
                true,
            ),
            (
                MultiTileCase::Strided2dBf16,
                bank_4096.span(),
                bank_4096.span(),
                true,
            ),
            (
                MultiTileCase::Single64 { fp32: None },
                bank_64_kn.span(),
                bank_64_nk.span(),
                true,
            ),
            (
                MultiTileCase::Single64 {
                    fp32: Some(BLayout::Kn),
                },
                bank_64_kn.span(),
                bank_64_nk.span(),
                true,
            ),
            (
                MultiTileCase::Single64 {
                    fp32: Some(BLayout::Nk),
                },
                bank_64_kn.span(),
                bank_64_nk.span(),
                true,
            ),
            (
                MultiTileCase::Fallback65Bf16,
                bank_65_kn.span(),
                bank_65_kn.span(),
                false,
            ),
        ] {
            case.compare(s, workspace, b_kn, b_nk, timed, reverse)?;
        }

        for (buf, bytes, label) in [
            (bank_kn, &kn_64_bytes, "kn_64"),
            (bank_nk, &nk_64_bytes, "nk_64"),
            (bank_4096, &b4096_bytes, "kn_4096"),
            (bank_64_kn, &b64_kn_bytes, "kn_65536"),
            (bank_64_nk, &b64_nk_bytes, "nk_65536"),
            (bank_65_kn, &b65_kn_bytes, "kn_66560"),
        ] {
            if s.download(buf)? != *bytes {
                return Err(format!("final {label} weight bank mismatch").into());
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::Arena;
    use crate::packets::SyncPool;
    use g2cf_proto::crypto::sha384;

    const BASE: u64 = 0x1001_6000_5000_0000;
    const SM: u64 = 0x1000_007f_fc50_0000;

    fn test_pool() -> SyncPool {
        SyncPool::new(SM, 512, 8, 640, 24).unwrap()
    }

    fn test_kernel() -> Authenticated<'static> {
        static TEXT: [u8; 32] = [0; 32];
        let mut spec = BF16_ADD;
        spec.text_sha384 = sha384(&TEXT);
        spec.authenticate(Kernel::binary(&TEXT).unwrap()).unwrap()
    }

    #[test]
    fn offline_validate_short_program_multi_tile_cases_and_guards() {
        let pool = test_pool();
        let cmd = Arena::hbm(BASE, 8 << 20).unwrap().backing();
        let data = Arena::hbm(BASE + (16 << 20), 64 << 20).unwrap().backing();
        let ws = data.subspan(0, 4 << 20).unwrap();
        let b_kn = data.subspan(4 << 20, 16 << 20).unwrap();
        let b_nk = data.subspan(20 << 20, 16 << 20).unwrap();

        for case in [
            MultiTileCase::DenseRowBf16 { count: 1 },
            MultiTileCase::DenseRowBf16 { count: 2 },
            MultiTileCase::DenseRowFp32 {
                layout: BLayout::Kn,
            },
            MultiTileCase::DenseRowFp32 {
                layout: BLayout::Nk,
            },
            MultiTileCase::Strided2dBf16,
            MultiTileCase::Single64 { fp32: None },
            MultiTileCase::Single64 {
                fp32: Some(BLayout::Kn),
            },
            MultiTileCase::Single64 {
                fp32: Some(BLayout::Nk),
            },
            MultiTileCase::Fallback65Bf16,
        ] {
            let l = case.layout();
            let span = ws.subspan(0, l.total_bytes as u64).unwrap();
            let nodes = case.nodes(span, b_kn, b_nk).unwrap();
            let long = Dag::new_long_runs(&nodes, &[data], cmd, &[], &pool).unwrap();
            let short = Dag::new_short_programs(&nodes, &[data], cmd, &[], &pool).unwrap();
            assert_eq!(long.schedule_report(), short.schedule_report());
            assert_eq!(long.increments(), short.increments());
            assert_eq!(long.counters(), short.counters());
            assert_eq!(long.stock_mme_wds(), short.stock_mme_wds());
            if case.expected_lists() == 1 {
                assert!(
                    short.image().1.len() < long.image().1.len(),
                    "expected command page reduction on {case:?}: short={} long={}",
                    short.image().1.len(),
                    long.image().1.len()
                );
            } else {
                assert_eq!(short.image().1, long.image().1);
            }

            let (inp, exp) = case.trial(7);
            assert_eq!(inp.len(), l.total_bytes);
            assert_eq!(exp.len(), l.total_bytes);
            assert!(inp[..GUARD].iter().all(|&b| b == POISON));
            assert!(exp[..GUARD].iter().all(|&b| b == POISON));
            assert!(exp[l.total_bytes - GUARD..].iter().all(|&b| b == POISON));
            // For strided A (a_stride > 64), padding columns 64..a_stride stay poisoned.
            if l.a_stride > 64 {
                for row in 0..l.m as usize {
                    let pad_start = l.a_off + (row * l.a_stride as usize + 64) * 2;
                    let pad_end = l.a_off + (row + 1) * l.a_stride as usize * 2;
                    assert!(exp[pad_start..pad_end].iter().all(|&b| b == POISON));
                }
            }
            for &c_off in &l.c_offs {
                assert!(inp[c_off..c_off + l.c_bytes].iter().all(|&b| b == POISON));
                assert_ne!(
                    &inp[c_off..c_off + l.c_bytes],
                    &exp[c_off..c_off + l.c_bytes]
                );
            }
        }
    }

    #[test]
    fn offline_validate_short_program_dense_mixed_and_two_lists_cases() {
        let pool = test_pool();
        let k = test_kernel();
        let cmd = Arena::hbm(BASE, 8 << 20).unwrap().backing();
        let code = Arena::hbm(BASE + (12 << 20), 65536).unwrap().backing();
        let data = Arena::hbm(BASE + (16 << 20), 16 << 20).unwrap().backing();
        let rows = data.subspan(0, (ROWS * PITCH) as u64).unwrap();
        let b_kn = data.subspan(4 << 20, (MAX_LONG * 8192) as u64).unwrap();
        let b_nk = data.subspan(6 << 20, (MAX_LONG * 8192) as u64).unwrap();

        let row = |i: usize| {
            rows.subspan((i * PITCH + GUARD) as u64, (2 * WORDS) as u64)
                .unwrap()
        };
        let add_node = |src: usize, dst: usize, bias: usize, first: bool| {
            Operation::Tpc(
                k.launch(
                    &[data, code],
                    code,
                    &[
                        Tensor::dense(row(src), &[128, 32]).unwrap(),
                        Tensor::dense(row(dst), &[128, 32]).unwrap(),
                    ],
                    &[u32::from(bits(bias))],
                    IndexSpace {
                        base: [0; 5],
                        grid: [1, 32, 1, 1, 1],
                        box_size: [1, 2, 1, 1, 1],
                        first_tpc: 0,
                    },
                    if first {
                        Cache::Prefetch
                    } else {
                        Cache::Resident
                    },
                )
                .unwrap(),
            )
        };

        // Use the same node constructor as the live driver. Assert both
        // controls have the specified barriers before testing their bytes.
        let make = |case: DenseCase| {
            case.graph(
                |i| Ok(row(i)),
                |a, b, c, d| Ok(add_node(a, b, c, d)),
                b_kn,
                b_nk,
            )
            .unwrap()
        };
        let width = |dag: &Dag| {
            dag.schedule_report()
                .unwrap()
                .groups
                .iter()
                .filter(|g| g.kind == WorkKind::MatrixRun)
                .map(|g| g.nodes.len())
                .collect::<Vec<_>>()
        };
        for case in [
            DenseCase::Bf16(2),
            DenseCase::Bf16(64),
            DenseCase::Fp32 {
                count: 32,
                layout: BLayout::Kn,
            },
            DenseCase::Fp32 {
                count: 64,
                layout: BLayout::Nk,
            },
            DenseCase::Mixed(16),
            DenseCase::Mixed(64),
            DenseCase::TwoLists,
        ] {
            let nodes = make(case);
            let long = Dag::new_long_runs(&nodes, &[data], cmd, &[(code, &k)], &pool).unwrap();
            let short =
                Dag::new_short_programs(&nodes, &[data], cmd, &[(code, &k)], &pool).unwrap();
            assert_eq!(long.schedule_report(), short.schedule_report());
            assert_eq!(width(&short), case.expected_widths());
            assert_eq!(long.increments(), short.increments());
            assert_eq!(long.counters(), short.counters());
            assert_eq!(short.stock_mme_wds() as usize, case.mme_wds());
            assert_eq!(short.independent_pairs(), 0);
            assert!(short.image().1.len() <= long.image().1.len());
            for (a, b) in long
                .mme_static_program_bytes()
                .unwrap()
                .into_iter()
                .zip(short.mme_static_program_bytes().unwrap())
            {
                assert!(b < a);
            }
        }
        // Regression control for the original ambiguous fixture. The last
        // eight siblings can legally be paired with the intervening TPC.
        let mut free = make(DenseCase::TwoLists);
        free[17].after = vec![1];
        let long = Dag::new_long_runs(&free, &[data], cmd, &[(code, &k)], &pool).unwrap();
        let short = Dag::new_short_programs(&free, &[data], cmd, &[(code, &k)], &pool).unwrap();
        assert_eq!(long.schedule_report(), short.schedule_report());
        assert_eq!(width(&short), vec![8, 16]);
        assert_eq!(short.independent_pairs(), 1);
        let mixed_nodes = make(DenseCase::Mixed(64));

        // Verify Mixed(64) trial poison: rows with j % 4 == 1 write only 17*64*2 bytes;
        // trailing bytes of those rows AND all 4 KiB guards remain 0xa5.
        let (inp_m, exp_m) = DenseCase::Mixed(64).trial(4);
        for r in 0..64 {
            let row_start = (r + 2) * PITCH + GUARD;
            if r % 4 == 1 {
                assert!(
                    exp_m[row_start + 17 * 64 * 2..row_start + 2 * WORDS]
                        .iter()
                        .all(|&b| b == POISON)
                );
            }
            assert!(
                exp_m[(r + 2) * PITCH..(r + 2) * PITCH + GUARD]
                    .iter()
                    .all(|&b| b == POISON)
            );
            assert!(
                exp_m[(r + 3) * PITCH - GUARD..(r + 3) * PITCH]
                    .iter()
                    .all(|&b| b == POISON)
            );
        }
        assert!(inp_m[PITCH..].iter().all(|&b| b == POISON));

        // Verify TwoLists trial expected outputs & guards (untouched rows 35..ROWS stay poisoned).
        let (inp_t, exp_t) = DenseCase::TwoLists.trial(2);
        assert!(inp_t[PITCH..].iter().all(|&b| b == POISON));
        assert!(exp_t[35 * PITCH..].iter().all(|&b| b == POISON));
        assert_ne!(
            &inp_t[19 * PITCH..20 * PITCH],
            &exp_t[19 * PITCH..20 * PITCH]
        );

        // Negative: insufficient command buffer fails closed on Dag::new_short_programs.
        let tiny = Arena::hbm(BASE, 2 * 4096).unwrap().backing();
        assert!(
            Dag::new_short_programs(&mixed_nodes, &[data], tiny, &[(code, &k)], &pool).is_err()
        );
    }
}
