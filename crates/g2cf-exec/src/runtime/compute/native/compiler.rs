// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fixed, pinned qualification jobs for the programmable compiler.
//! No user-supplied text, program or digest enters the live path.
use super::*;
use crate::tpc::{
    Element::{Bf16, F32, U32},
    Operand::{self, Input, Output},
    native::{
        compiler::{Program, Type},
        pin,
    },
};

const ROWS: usize = 384;
const SPACE: IndexSpace = IndexSpace {
    base: [0; 5],
    grid: [1, ROWS as u32, 1, 1, 1],
    box_size: [1, 16, 1, 1, 1],
    first_tpc: 0,
};
const PINS: &str = include_str!("compiler.sha384");
#[derive(Clone, Copy)]
enum Example {
    Copy,
    Distance,
    Words,
    Fused,
    Pair,
    Mean,
}
use Example::*;
impl Example {
    fn spec(self) -> (&'static str, &'static str, &'static [Operand]) {
        match self {
            Copy => (
                "copy",
                include_str!("../../../../tpc/examples/copy.tpc"),
                &[Input(U32), Output(U32)],
            ),
            Distance => (
                "squared-distance",
                include_str!("../../../../tpc/examples/squared-distance.tpc"),
                &[Input(F32), Input(F32), Output(F32), Output(F32)],
            ),
            Words => (
                "words",
                include_str!("../../../../tpc/examples/words.tpc"),
                &[Input(U32), Input(U32), Output(U32)],
            ),
            Fused => (
                "fused",
                include_str!("../../../../tpc/examples/fused.tpc"),
                &[Input(F32), Input(F32), Output(F32), Output(U32)],
            ),
            Pair => (
                "bf16-pair",
                include_str!("../../../../tpc/examples/bf16-pair.tpc"),
                &[Input(Bf16), Input(Bf16), Output(Bf16)],
            ),
            Mean => (
                "mean",
                include_str!("../../../../tpc/examples/mean.tpc"),
                &[Input(Bf16), Input(Bf16), Output(F32)],
            ),
        }
    }

    // Small dyadic operands make both reduction orders exact. Vary every row,
    // including the final row of each engine's box, and change data on reuse.
    fn buffers(self, warm: bool) -> (Vec<u8>, Vec<u8>) {
        let slots = self.spec().2.len();
        let mut initial = vec![if warm { 0x5a } else { 0xa5 }; start(slots)];
        let mut expected = initial.clone();
        for r in 0..ROWS {
            let n = |i: usize| (r * 131 + i * 37 + if warm { 53 } else { 0 }) as u32;
            let mut put = |slot: usize, i: usize, bytes: &[u8]| {
                let pos = start(slot) + r * pitch(slot) + i * bytes.len();
                if matches!(self.spec().2[slot], Input(_)) {
                    initial[pos..pos + bytes.len()].copy_from_slice(bytes);
                }
                expected[pos..pos + bytes.len()].copy_from_slice(bytes);
            };
            let mut total = 0f32;
            for i in 0..if matches!(self, Pair | Mean) { 128 } else { 64 } {
                let k = n(i);
                match self {
                    Copy | Words => {
                        let x = k.wrapping_mul(0x9876abcd);
                        let y = (!k).wrapping_mul(0x1234567);
                        put(0, i, &x.to_le_bytes());
                        if matches!(self, Copy) {
                            put(1, i, &x.to_le_bytes());
                        } else {
                            put(1, i, &y.to_le_bytes());
                            put(
                                2,
                                i,
                                &((x ^ 4042260481) | (y & x)).wrapping_add(y).to_le_bytes(),
                            );
                        }
                    }
                    Distance | Fused => {
                        let (x, y) = if matches!(self, Fused) {
                            (
                                1. + (k % 127 + 1) as f32 * f32::EPSILON,
                                1. - (k % 31 + 1) as f32 * f32::EPSILON,
                            )
                        } else {
                            ((k % 73) as f32 - 36., (k % 23) as f32 - 11.)
                        };
                        put(0, i, &x.to_le_bytes());
                        put(1, i, &y.to_le_bytes());
                        if matches!(self, Fused) {
                            let a = x.mul_add(y, -1.);
                            put(2, i, &a.to_le_bytes());
                            put(3, i, &(a + x).to_le_bytes());
                        } else {
                            let a = (x - y) * (x - y);
                            put(3, i, &a.to_le_bytes());
                            total += a;
                        }
                    }
                    Pair | Mean => {
                        let x = (k % 29 + 1) as f32;
                        let y = (k % 7 + 1) as f32;
                        put(0, i, &bf16(x).to_le_bytes());
                        put(1, i, &bf16(y).to_le_bytes());
                        if matches!(self, Pair) {
                            put(2, i, &bf16(y - 2. * x).to_le_bytes());
                        } else {
                            total += x * y;
                        }
                    }
                }
            }
            if matches!(self, Mean) {
                total /= 128.;
            }
            if matches!(self, Distance | Mean) {
                for i in 0..64 {
                    put(2, i, &total.to_le_bytes());
                }
            }
        }
        (initial, expected)
    }
}

fn pitch(i: usize) -> usize {
    384 + 128 * (i % 2)
}
fn start(i: usize) -> usize {
    PAD * (i + 1) + (0..i).map(|j| pitch(j) * ROWS).sum::<usize>()
}
fn layout(pool: Span, ops: &[Operand]) -> Result<(Span, Vec<Tensor>)> {
    let whole = pool.subspan(0, start(ops.len()) as u64)?;
    let mut views = Vec::new();
    for (i, &op) in ops.iter().enumerate() {
        let lanes = if op.element() == Bf16 { 128 } else { 64 };
        views.push(Tensor {
            buffer: whole.subspan(start(i) as u64, ((ROWS - 1) * pitch(i) + ROW) as u64)?,
            size: [lanes, ROWS as u32, 1, 1, 1],
            stride: [1, pitch(i) as u32 * lanes / 256, 0, 0, 0],
        });
    }
    Ok((whole, views))
}

fn matrix(mut ctx: Option<&mut TpcContext>) -> Result<()> {
    let pool = Arena::hbm(0x1001_6000_5000_0000, 32 << 20)?.backing();
    let code = pool.subspan(0, KERNEL_BYTES)?;
    let data = pool.subspan(KERNEL_BYTES, pool.bytes() - KERNEL_BYTES)?;
    for case in [Copy, Distance, Words, Fused, Pair, Mean] {
        let (name, src, ops) = case.spec();
        let p = Program::parse(src)?;
        let actual: Vec<_> = p
            .inputs()
            .iter()
            .chain(p.outputs())
            .enumerate()
            .map(|(i, t)| {
                let e = match t.ty {
                    Type::Bf16 => Bf16,
                    Type::U32 => U32,
                    Type::F32 => F32,
                };
                if i < p.inputs().len() {
                    Input(e)
                } else {
                    Output(e)
                }
            })
            .collect();
        if actual != ops {
            return Err("compiler operand mismatch".into());
        }
        for u in [1, 2, 4, 8] {
            let image = p.compile(u)?;
            let spec = KernelSpec {
                text_sha384: pin(PINS, &format!("{name}-{u}.bin"))?,
                operands: ops,
                scalar_words: 0,
                validate: |t, _, space| {
                    if *space != SPACE
                        || t.iter().enumerate().any(|(i, v)| {
                            let lanes = v.size[0];
                            !matches!(lanes, 64 | 128)
                                || v.size != [lanes, ROWS as u32, 1, 1, 1]
                                || v.stride != [1, pitch(i) as u32 * lanes / 256, 0, 0, 0]
                        })
                    {
                        return Err(packets::PacketError::Job);
                    }
                    Ok(())
                },
            };
            let auth = spec.authenticate(Kernel::binary(&image.text)?)?;
            let (_, views) = layout(data, ops)?;
            for cache in [Cache::Prefetch, Cache::Resident] {
                auth.launch(&[pool], code, &views, &[], SPACE, cache)?;
            }
            if let Some(c) = ctx.as_deref_mut() {
                let (whole, views) = layout(c.data(), ops)?;
                let before = c.completions()[0];
                {
                    let mut job = c.prepare(&auth, &views, &[], SPACE)?;
                    for warm in [false, true] {
                        let (input, expected) = case.buffers(warm);
                        job.upload(whole, &input)?;
                        println!("launch {name}-{u} resident={warm}");
                        job.run()?;
                        let got = job.download(whole)?;
                        if got.len() != expected.len() {
                            return Err("short readback".into());
                        }
                        if let Some(i) = got.iter().zip(&expected).position(|(a, b)| a != b) {
                            return Err(format!(
                                "{name}-{u} resident={warm} byte {i}: got {} expected {}",
                                got[i], expected[i]
                            )
                            .into());
                        }
                    }
                }
                if c.completions()[0] != before + 2 {
                    return Err("wrong completion count".into());
                }
            }
            println!(
                "PASS {name}-{u} live={} bytes={}",
                ctx.is_some(),
                image.text.len()
            );
        }
    }
    Ok(())
}

pub fn check() -> Result<()> {
    matrix(None)
}
pub fn live() -> Result<()> {
    check()?;
    let mut ctx = TpcContext::with_shared(4 << 20)?;
    matrix(Some(&mut ctx))?;
    ctx.close()
}

#[test]
fn compiler_contracts() {
    check().unwrap();
}
