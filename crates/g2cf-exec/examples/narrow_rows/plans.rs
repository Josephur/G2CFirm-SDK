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
    /// FP8 exponent biases of A and B.
    pub biases: [u8; 2],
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
                    let a = Fp8Matrix::new(a, asz, k, self.biases[0]);
                    let b = Fp8Matrix::new(b, bsz, ldb, self.biases[1]);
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
            biases: [7; 2],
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

/// Every mix of HBM and SRAM for A, B and C, for each row mapping.
pub fn placements() -> Vec<Case> {
    let mut out = vec![];
    for bits in 0..8 {
        let sram = [0, 1, 2].map(|i| bits >> i & 1 == 1);
        let mut add = |shape, layout, fp8, fp32, arms| {
            out.push(Case {
                shape,
                layout,
                fp8,
                fp32,
                biases: [7; 2],
                sram,
                arms,
            })
        };
        const BLOCKS: &[Arm] = &[Std, Block(128), Block(256), Block(512)];
        const LOOPS: &[Arm] = &[Std, Block(512), Loop];
        const SPLIT: &[Arm] = &[Std, Split, SplitLoop(false), SplitLoop(true)];
        for n in [128, 256, 512, 1536, 4096] {
            // Eight outputs and both inputs have to fit in SRAM.
            let m = if n == 4096 { 256 } else { 512 };
            for (fp8, fp32) in [(false, false), (false, true), (true, true)] {
                add([m, 1024, n], Nk, fp8, fp32, BLOCKS);
                if n <= 512 {
                    add([1024, 640, n], Nk, fp8, fp32, LOOPS);
                }
            }
        }
        for fp8 in [false, true] {
            // The tall walk takes BF16 only.
            let arms: &[_] = if fp8 {
                &[Std, Split]
            } else {
                &[Std, Tall, Split]
            };
            for n in [128, 256] {
                add([256, 2048, n], Kn, fp8, true, arms);
            }
            add([1024, 2048, 128], Kn, fp8, true, SPLIT);
        }
    }
    out
}

/// Every K, with a different M each time.
pub fn sizes() -> Vec<Case> {
    let mut out = vec![];
    let mut add = |shape, layout, fp8, fp32, arms| {
        out.push(Case {
            shape,
            layout,
            fp8,
            fp32,
            biases: [7; 2],
            sram: HHH,
            arms,
        })
    };
    for i in 1..=8 {
        for (j, n) in [128, 256, 1024, 2560].into_iter().enumerate() {
            let m = 96 + 32 * ((7 * i + 13 * j as u32) % 58);
            for (fp8, fp32) in [(false, false), (false, true), (true, true)] {
                let arms = &[Std, Block(128), Block(256), Block(512)];
                add([m, 128 * i, n], Nk, fp8, fp32, arms);
            }
        }
    }
    for i in 2..=32 {
        let n = if i % 2 == 0 { 128 } else { 256 };
        let m = 16 * (1 + 11 * i % 64);
        for fp8 in [false, true] {
            add([m, 128 * i, n], Kn, fp8, true, &[Std, Split]);
        }
        let m = [128, 256, 512, 544, 800][i as usize % 5];
        add([m, 128 * i, 128], Kn, false, true, &[Std, Tall]);
    }
    out
}

/// Row blocks, split rows and both loops at every pair of FP8 biases.
pub fn biases() -> Vec<Case> {
    let mut out = vec![];
    for a in [3, 7, 11, 15] {
        for b in [3, 7, 11, 15] {
            let mut add = |shape, layout, arms| {
                out.push(Case {
                    shape,
                    layout,
                    fp8: true,
                    fp32: true,
                    biases: [a, b],
                    sram: HHH,
                    arms,
                })
            };
            let blocks = &[Std, Block(128), Block(256), Block(512)];
            add([800, 384, 128], Nk, blocks);
            add([512, 1024, 2560], Nk, blocks);
            add([1024, 512, 1024], Nk, &[Std, Block(512), Loop]);
            let split = &[Std, Split, SplitLoop(false), SplitLoop(true)];
            add([272, 1152, 256], Kn, &[Std, Split]);
            add([1024, 4096, 128], Kn, split);
            // The constructor splits these rows by itself.
            add([4096, 512, 128], Kn, split);
        }
    }
    out
}

pub fn offline() -> Result<()> {
    // Same footprints as the live run. Plans above 2048 rows need HBM.
    let hbm = 0x1001_6000_1000_0000;
    let place = |sram, offset: u64| if sram { SRAM_BASE_ADDR } else { hbm } + offset;
    let mut plans = 0;
    for case in [cases(), placements(), sizes(), biases()].concat() {
        for &arm in case.arms {
            // One after the other, as in the live pools.
            let [m, k, _] = case.shape.map(u64::from);
            let wide = u64::from(case.columns());
            let input = u64::from(case.in_bytes());
            let mut at = 0;
            let mut next = |sram, bytes: u64| {
                let base = place(sram, at);
                at += bytes.next_multiple_of(4096);
                base
            };
            let bases = [
                next(case.sram[0], m * k * input),
                next(case.sram[1], k * wide * input),
                next(case.sram[2], m * wide * u64::from(case.out_bytes())),
            ];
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
