// SPDX-License-Identifier: MIT OR Apache-2.0
use g2cf_exec::packets::dag::Operation;
use g2cf_mme_desc::{
    BLayout::{self, Kn, Nk},
    Bf16Matrix, Fp8Matrix, Fp32Gemm, Fp32Matrix, Gemm,
};
use g2cf_proto::mem_map::SRAM_BASE_ADDR;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    /// 64-row tiles, in stacks of up to 2048 rows.
    Std,
    /// The row loop with N padded to 512 columns.
    Pad,
    Block(u32),
    Loop,
    Tall,
    Split,
    SplitLoop(bool),
}
use Arm::*;

#[derive(Clone, Copy, Debug)]
pub struct Case {
    pub shape: [u32; 3],
    pub layout: BLayout,
    pub fp8: bool,
    pub fp32: bool,
    /// Place A, B and C in SRAM instead of HBM.
    pub sram: [bool; 3],
    pub arms: &'static [Arm],
}

/// Independent products per call. They share A and B.
pub const PRODUCTS: u32 = 8;

impl Case {
    /// Columns of B present in memory, including the padded control.
    pub fn columns(&self) -> u32 {
        if self.arms.contains(&Pad) {
            512
        } else {
            self.shape[2]
        }
    }
    pub fn out_columns(&self, arm: Arm) -> u32 {
        if arm == Pad { 512 } else { self.shape[2] }
    }
    pub fn in_bytes(&self) -> u32 {
        if self.fp8 { 1 } else { 2 }
    }
    pub fn out_bytes(&self) -> u32 {
        if self.fp32 { 4 } else { 2 }
    }

    pub fn product(&self, arm: Arm, [a, b, c]: [u64; 3]) -> Result<Vec<Operation>> {
        let [m, k, _] = self.shape;
        let n = self.out_columns(arm);
        let height = if arm == Std { 2048 } else { m };
        let mut ops = vec![];
        for first in (0..m).step_by(height as usize) {
            let rows = height.min(m - first);
            let a = a + u64::from(first) * u64::from(k * self.in_bytes());
            let c = c + u64::from(first) * u64::from(n * self.out_bytes());
            let ldb = if self.layout == Nk { k } else { n };
            let [asz, bsz, csz] = [rows * k, k * n, rows * n].map(u64::from);
            let bf = |addr, elements: u64, stride| Bf16Matrix::new(addr, 2 * elements, stride);
            let missing = || format!("{arm:?} refused for {self:?}");
            ops.push(if self.fp32 {
                let c = Fp32Matrix::new(c, 4 * csz, n);
                let g = if self.fp8 {
                    let a = Fp8Matrix::new(a, asz, k, 7);
                    let b = Fp8Matrix::new(b, bsz, ldb, 7);
                    Fp32Gemm::fp8_143(rows, k, n, self.layout, a, b, c)?
                } else {
                    Fp32Gemm::new(rows, k, n, self.layout, bf(a, asz, k), bf(b, bsz, ldb), c)?
                };
                let g = match arm {
                    Std | Pad => Some(g),
                    Block(h) => g.with_row_block(h),
                    Loop => g.with_row_loop(),
                    Tall => g.with_tall_rows(),
                    Split => g.with_split_rows(),
                    SplitLoop(keep) => g.with_split_loop(keep),
                };
                Operation::Fp32(g.ok_or_else(missing)?)
            } else {
                let g = Gemm::bf16_nk(rows, k, n, bf(a, asz, k), bf(b, bsz, k), bf(c, csz, n))?;
                let g = match arm {
                    Std => Some(g),
                    Block(h) => g.with_row_block(h),
                    Loop | Pad => g.with_row_loop(),
                    _ => None,
                };
                Operation::Gemm(g.ok_or_else(missing)?)
            });
        }
        Ok(ops)
    }
}

const HHH: [bool; 3] = [false; 3];
const HSS: [bool; 3] = [false, true, true];
const SSS: [bool; 3] = [true; 3];

pub fn cases() -> Vec<Case> {
    let mut out = vec![];
    let mut add = |shape, layout, fp8, fp32, sram, arms| {
        out.push(Case {
            shape,
            layout,
            fp8,
            fp32,
            sram,
            arms,
        })
    };
    for sram in [HHH, SSS] {
        // The constructors keep products above 2048 rows in HBM.
        let tall = if sram[0] { 2048 } else { 4096 };
        for n in [128, 256] {
            // Short reductions with N×K weights, BF16 then FP32 output.
            add(
                [tall, 128, n],
                Nk,
                false,
                false,
                sram,
                &[Std, Pad, Block(512), Loop],
            );
            add(
                [tall, 128, n],
                Nk,
                false,
                true,
                sram,
                &[Std, Block(512), Loop],
            );
            add(
                [1536, 1024, n],
                Nk,
                false,
                false,
                sram,
                &[Std, Pad, Block(512), Loop],
            );
            for m in [128, 256, 512] {
                let arms: &[_] = &[Std, Block(128), Block(256), Block(512)];
                add([m, 128, n], Nk, false, false, sram, arms);
            }
        }
    }
    // Clipped last blocks: 32, 96, 160 and 288 rows after a full one.
    for m in [544, 608, 672, 800] {
        for n in [128, 256] {
            let arms: &[_] = &[Std, Block(128), Block(256), Block(512)];
            add([m, 384, n], Nk, false, false, HHH, arms);
        }
        add([m, 384, 128], Kn, false, true, HHH, &[Std, Tall, Split]);
        add([m, 384, 128], Nk, false, true, HHH, &[Std, Tall]);
    }
    for sram in [HHH, HSS, SSS] {
        for n in [128, 256, 512] {
            for m in [128, 256] {
                if n == 512 {
                    add([m, 4096, n], Kn, false, true, sram, &[Std, Tall]);
                } else {
                    add([m, 4096, n], Kn, false, true, sram, &[Std, Tall, Split]);
                }
                add([m, 4096, n], Nk, false, true, sram, &[Std, Tall]);
            }
        }
    }
    for sram in [HHH, SSS] {
        let (tall, most) = if sram[0] { (2048, 2048) } else { (2560, 8192) };
        for fp8 in [false, true] {
            for m in [16, 48, 128, 256, 512] {
                add([m, 4096, 128], Kn, fp8, true, sram, &[Std, Split]);
            }
            for m in [1024, tall] {
                let arms: &[_] = if fp8 {
                    &[Std, Split, SplitLoop(false), SplitLoop(true)]
                } else {
                    &[Std, Split, SplitLoop(false)]
                };
                add([m, 4096, 128], Kn, fp8, true, sram, arms);
            }
            let arms = &[Std, Split, SplitLoop(false), SplitLoop(true)];
            add([most, 512, 128], Kn, fp8, true, sram, arms);
        }
    }
    out
}

pub fn offline() -> Result<()> {
    // Same footprints as the live run. Plans above 2048 rows need HBM.
    let hbm = 0x1001_6000_1000_0000;
    let place = |sram, offset: u64| if sram { SRAM_BASE_ADDR } else { hbm } + offset;
    let mut plans = 0;
    for case in cases() {
        for &arm in case.arms {
            let [a, b, c] = case.sram;
            let bases = [place(a, 0), place(b, 40 << 20), place(c, 44 << 20)];
            for op in case.product(arm, bases)? {
                let (tiles, g) = match &op {
                    Operation::Gemm(g) => (g.tile_count(), g.descriptor(0, 0, 0)?),
                    Operation::Fp32(g) => (g.tile_count(), g.descriptor(0, 0, 0)?),
                    _ => return Err("unexpected operation".into()),
                };
                assert!(tiles > 0 && g.words()[0] == 0);
                plans += 1;
            }
        }
    }
    println!("PASS narrow row plans={plans}");
    Ok(())
}
