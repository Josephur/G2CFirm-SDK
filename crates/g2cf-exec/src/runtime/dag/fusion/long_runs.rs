// SPDX-License-Identifier: MIT OR Apache-2.0
//! Generic matched qualification driver comparing `prepare_long_runs` against
//! `prepare_wide_pairs` on 32..=64-WD BF16/FP32 dense runs and representative
//! multi-tile products (including >64-tile fallback), forward and reverse, with
//! complete output, guard, counter, marker and worker checks.
use super::*;
use crate::packets::dag::WorkKind;
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix};

const MIN_LONG: usize = 32;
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
    Fp32 { count: usize, layout: BLayout },
}

impl DenseCase {
    fn count(self) -> usize {
        match self {
            Self::Bf16(n) | Self::Fp32 { count: n, .. } => n,
        }
    }

    fn graph(
        self,
        f: &Fixture<'_>,
        b: &DagBinder<'_>,
        bank_kn: ResidentBuffer,
        bank_nk: ResidentBuffer,
    ) -> Result<Vec<Node>> {
        let mut nodes = vec![Node {
            op: f.add(b, 0, 1, 1, true)?,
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
                        f.row(1)?.address(),
                        bank_kn.subspan((j * 8192) as u64, 8192)?.address(),
                        f.row(j + 2)?.address(),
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
                // 32x64 BF16 input (4096 B subview of row 1) x 64x64 B -> 32x64 FP32 (8192 B row).
                let a_span = f.row(1)?.subspan(0, 4096)?;
                let a = Bf16Matrix::new(a_span.address(), 4096, 64);
                for j in 0..count {
                    let b_span = bank.subspan((j * 8192) as u64, 8192)?;
                    let b_mat = Bf16Matrix::new(b_span.address(), 8192, 64);
                    let c_mat = Fp32Matrix::new(f.row(j + 2)?.address(), 8192, 64);
                    let op = Operation::Fp32(Fp32Gemm::new(32, 64, 64, layout, a, b_mat, c_mat)?);
                    nodes.push(Node { op, after: vec![0] });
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
        let bind = |b: &DagBinder<'_>| self.graph(f, b, bank_kn, bank_nk);
        let mut plans = if reverse {
            [s.prepare_long_runs(bind)?, s.prepare_wide_pairs(bind)?]
        } else {
            [s.prepare_wide_pairs(bind)?, s.prepare_long_runs(bind)?]
        };
        if reverse {
            plans.reverse();
        }
        let n = self.count();
        let wide_lists = n.div_ceil(31);
        let report = plans[1]
            .schedule_report()
            .ok_or("missing long-run schedule")?;
        let run_widths = report
            .groups
            .iter()
            .filter(|g| g.kind == WorkKind::MatrixRun)
            .map(|g| g.nodes.len())
            .collect::<Vec<_>>();
        println!(
            "LONG_DENSE {self:?} widths={run_widths:?} credits={:?} pages={:?}",
            plans.each_ref().map(PreparedDag::increments),
            plans.each_ref().map(PreparedDag::command_pages)
        );
        if run_widths != [n]
            || !report.order().eq(0..=n)
            || plans[1].independent_pairs() != 0
            || plans[0].increments() != plans[1].increments() + (wide_lists - 1) as u32
            || plans[0].counters() != plans[1].counters()
        {
            return Err("unexpected dense long-run schedule or signal mismatch".into());
        }
        Comparison {
            labels: ["wide-pairs", "long-runs"],
            rows: f.rows,
            pitch: PITCH,
            workers: [2 * wide_lists + 24, 2 + 24],
            mme_wds: n as u32,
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
    /// Dense 2048x64x64 BF16 (32 tiles per product); count=1 -> 32 WDs, count=2 -> 64 WDs.
    DenseRowBf16 { count: usize },
    /// Dense 2048x64x64 FP32 (32 tiles), Kn or Nk.
    DenseRowFp32 { layout: BLayout },
    /// Strided 2D 193x64x4096 BF16 (4 row tiles x 4 col tiles = 16 tiles, a_stride = 128).
    Strided2dBf16,
    /// Single 64-tile product: 1x64x65536 (a_stride = 128), BF16 or FP32 Kn/Nk.
    Single64 { fp32: Option<BLayout> },
    /// Single 65-tile product: 1x64x66560 (a_stride = 128), BF16 (>64 fallback).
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

    fn expected_long_lists(self) -> usize {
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
            // Any padding columns (64..a_stride) stay poisoned with 0xa5.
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
            [s.prepare_long_runs(bind)?, s.prepare_wide_pairs(bind)?]
        } else {
            [s.prepare_wide_pairs(bind)?, s.prepare_long_runs(bind)?]
        };
        if reverse {
            plans.reverse();
        }
        let wds = self.total_wds();
        let wide_lists = wds as usize;
        let long_lists = self.expected_long_lists();
        let report = plans[1]
            .schedule_report()
            .ok_or("missing multi-tile long-run schedule")?;
        println!(
            "LONG_MULTI {self:?} wds={wds} credits={:?} pages={:?}",
            plans.each_ref().map(PreparedDag::increments),
            plans.each_ref().map(PreparedDag::command_pages)
        );
        let want_kind = if long_lists == 1 {
            WorkKind::MatrixRun
        } else {
            WorkKind::Matrix
        };
        if !report.order().eq(0..l.count)
            || report.groups.len() != 1
            || report.groups[0].kind != want_kind
            || plans[0].increments() != wide_lists as u32
            || plans[1].increments() != long_lists as u32
            || plans[0].counters() != [0, 0]
            || plans[1].counters() != [0, 0]
        {
            return Err("unexpected multi-tile long-run schedule or counters".into());
        }
        // Build a trial closure that returns exact `workspace.bytes()` slices
        // (keeping any trailing workspace pages poisoned with 0xa5).
        let ws_len = workspace.bytes() as usize;
        Comparison {
            labels: ["wide-pairs", "long-runs"],
            rows: workspace,
            pitch: GUARD,
            workers: [2 * wide_lists, 2 * long_lists],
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

/// Matched qualification driver comparing `prepare_long_runs` against
/// `prepare_wide_pairs` on 32..=64-WD BF16/FP32 dense runs and representative
/// multi-tile products, forward or reverse, with complete output/guard checks.
pub fn long_run_sweep(path: &Path, reverse: bool) -> Result<()> {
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

        // 1. Dense BF16 single-tile runs for every width 32..=64.
        for n in MIN_LONG..=MAX_LONG {
            let timed = matches!(n, 32 | 48 | 60 | 61 | 62 | 63 | 64);
            DenseCase::Bf16(n).compare(s, f, bank_kn, bank_nk, timed, reverse)?;
        }

        // 2. Dense FP32 single-tile runs in both Kn and Nk layouts across 32..=64.
        for layout in [BLayout::Kn, BLayout::Nk] {
            for count in [32, 48, 60, 61, 62, 63, 64] {
                let timed = matches!(count, 32 | 63 | 64);
                DenseCase::Fp32 { count, layout }
                    .compare(s, f, bank_kn, bank_nk, timed, reverse)?;
            }
        }

        // 3. Representative multi-tile products (BF16 and FP32, dense and strided,
        //    single-product and multi-product, plus 65-tile fallback).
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

    #[test]
    fn offline_validate_all_multi_tile_driver_cases_and_reference_guards() {
        const BASE: u64 = 0x1001_6000_5000_0000;
        const SM: u64 = 0x1000_007f_fc50_0000;
        let pool = SyncPool::new(SM, 512, 8, 640, 24).unwrap();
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
            let wide = Dag::new_wide_pairs(&nodes, &[data], cmd, &[], &pool).unwrap();
            let long = Dag::new_long_runs(&nodes, &[data], cmd, &[], &pool).unwrap();
            assert_eq!(wide.increments(), case.total_wds());
            assert_eq!(long.increments(), case.expected_long_lists() as u32);
            assert_eq!(long.stock_mme_wds(), case.total_wds());
            assert_eq!(long.counters(), [0, 0]);
            let (inp, exp) = case.trial(3);
            assert_eq!(inp.len(), l.total_bytes);
            assert_eq!(exp.len(), l.total_bytes);
            // Leading and trailing 4 KiB guards stay poisoned in both input and reference.
            assert!(inp[..GUARD].iter().all(|&b| b == POISON));
            assert!(exp[..GUARD].iter().all(|&b| b == POISON));
            assert!(exp[l.total_bytes - GUARD..].iter().all(|&b| b == POISON));
            // Input C region is poisoned while expected C region is populated.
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
    fn offline_validate_dense_driver_trials_and_banks() {
        let (kn, nk) = build_rotation_banks();
        assert_eq!(kn.len(), MAX_LONG * 8192);
        assert_eq!(nk.len(), MAX_LONG * 8192);
        // Verify Nk bank is the exact transpose of Kn bank for every rotation matrix.
        for i in 0..MAX_LONG {
            for k in 0..64 {
                for c in 0..64 {
                    let a = i * 8192 + 2 * (k * 64 + c);
                    let b = i * 8192 + 2 * (c * 64 + k);
                    assert_eq!(kn[a..a + 2], nk[b..b + 2]);
                }
            }
        }
        let w_kn = build_wide_permutation_bank(65536, BLayout::Kn);
        let w_nk = build_wide_permutation_bank(65536, BLayout::Nk);
        for col in [0usize, 1, 63, 64, 1023, 1024, 65535] {
            let k = (col + 1) % 64;
            let p_kn = 2 * (k * 65536 + col);
            let p_nk = 2 * (col * 64 + k);
            assert_eq!(&w_kn[p_kn..p_kn + 2], &bf16_bytes(1));
            assert_eq!(&w_nk[p_nk..p_nk + 2], &bf16_bytes(1));
        }
        for case in [
            DenseCase::Bf16(32),
            DenseCase::Bf16(64),
            DenseCase::Fp32 {
                count: 32,
                layout: BLayout::Kn,
            },
            DenseCase::Fp32 {
                count: 64,
                layout: BLayout::Nk,
            },
        ] {
            let (inp, exp) = case.trial(5);
            assert_eq!(inp.len(), ROWS * PITCH);
            assert_eq!(exp.len(), ROWS * PITCH);
            for row in 0..ROWS {
                let start = row * PITCH;
                assert!(inp[start..start + GUARD].iter().all(|&b| b == POISON));
                assert!(exp[start..start + GUARD].iter().all(|&b| b == POISON));
                assert!(
                    exp[start + PITCH - GUARD..start + PITCH]
                        .iter()
                        .all(|&b| b == POISON)
                );
            }
            assert!(inp[PITCH..].iter().all(|&b| b == POISON));
            assert_ne!(&inp[2 * PITCH..3 * PITCH], &exp[2 * PITCH..3 * PITCH]);
        }
    }
}
