// SPDX-License-Identifier: MIT OR Apache-2.0
//! Optional qualification of native pointwise kernels with stock firmware.
//! Only the separate comparison mode reads compiler-generated fixtures.
use super::*;
pub mod bf16;
pub mod compiler;
pub mod quant;
use crate::{
    golden::bf16,
    kernel::Kernel,
    tpc::{
        Authenticated, BF16_ADD, Cache, IndexSpace, KERNEL_BYTES, KernelSpec, Tensor,
        native::{Plan, Pointwise},
    },
};
use Pointwise::*;
use g2cf_proto::crypto::sha256;

const PAD: usize = 32 << 10;
const ROW: usize = 256;
const ALL: u32 = 512;
const ARGS: [[u32; 2]; 5] = [
    [0x3fa0, 0xbfc0],
    [0x3f80, 0x3f81],
    [0x8000, 0x0000],
    [0x0001, 0x7f7f],
    [0xbba1, 0x0020],
];
// SHA-256 over all 65,536 ascending little-endian BF16 words after each
// transformation, independently generated with the two compiler fixtures.
const DIGESTS: [[&str; 2]; 5] = [
    [
        "928e4e08a48229958e0b2d04712a7a23edd80a78f93c79071a8a647365922c01",
        "6d83215721e82dbaed3d8e5d9e1bec4682ea82a3336cf66bbc8aa7f533dc125a",
    ],
    [
        "e1b6938b6feaff7f513a4566dbc074b4a0a700db1c9da0611647312398a53969",
        "ffcf23c3ba96746325297abb81b121fe0d3dd4e446de2df33faaa16e2328841a",
    ],
    [
        "6104a3e937ddc4888db25ca12a2b8f848246e039e025ede30048844d9d54011b",
        "535ab6c802c88bdb9ccd75bd1d06461c8abe5bd0f70c184cd6f5d939a9138134",
    ],
    [
        "a2d457dec39b8a61e9d162ae5d34baecc171b8aa82f335bd40cc53669b94baed",
        "ea65dbf885b20b93059980ea03d6f72a8d3ce66f6b22ac9465022cc778c8d397",
    ],
    [
        "29ba25b063f43bcc2f2df565415b6a244803753a2066f833eb5587fe98ab59c5",
        "535ab6c802c88bdb9ccd75bd1d06461c8abe5bd0f70c184cd6f5d939a9138134",
    ],
];

fn plans(kernel: Pointwise) -> impl Iterator<Item = Plan> {
    [1, 2, 4, 8]
        .into_iter()
        .map(move |unroll| Plan { kernel, unroll })
}

#[derive(Clone, Copy)]
struct Case {
    kernel: Pointwise,
    rows: u32,
    pitch: [usize; 2],
    // Some selects an exhaustive input sweep and its independent digest.
    sweep: Option<usize>,
}

impl Case {
    fn scalars(&self) -> &[u32] {
        let args = &ARGS[self.sweep.unwrap_or(0)];
        match self.kernel {
            Bf16Copy => &[],
            Bf16Add => &args[..1],
            Bf16AddMul => args,
            U32XorAdd => &[0x812e_fff1, 0xffff_f567],
        }
    }

    fn grid(&self) -> IndexSpace {
        let width = if self.rows == ALL { 24 } else { self.rows / 24 };
        IndexSpace {
            base: [0; 5],
            grid: [1, self.rows, 1, 1, 1],
            box_size: [1, width, 1, 1, 1],
            first_tpc: 0,
        }
    }

    fn starts(&self) -> [usize; 2] {
        [PAD, 2 * PAD + self.pitch[0] * self.rows as usize]
    }

    fn layout(&self, data: Span) -> Result<(Span, [Tensor; 2])> {
        let lanes = if self.kernel == U32XorAdd { 64 } else { 128 };
        let size = self.starts()[1] + self.pitch[1] * self.rows as usize + PAD;
        let whole = data.subspan(0, size as u64)?;
        let view = |i: usize| -> Result<Tensor> {
            let pitch = self.pitch[i];
            let len = (self.rows as usize - 1) * pitch + ROW;
            Ok(Tensor {
                buffer: whole.subspan(self.starts()[i] as u64, len as u64)?,
                size: [lanes, self.rows, 1, 1, 1],
                stride: [1, (pitch * lanes as usize / ROW) as u32, 0, 0, 0],
            })
        };
        Ok((whole, [view(0)?, view(1)?]))
    }

    // Dense finite benchmark vectors have exact FP32 intermediates. A
    // multiply adds positive zero as on the TPC, including at cancellation.
    fn row(&self, rank: usize, reverse: bool) -> ([u8; ROW], [u8; ROW]) {
        let mut input = [0; ROW];
        let mut output = [0; ROW];
        if self.kernel == U32XorAdd {
            let args = self.scalars();
            for lane in 0..64 {
                let n = (rank * 64 + lane) as u32;
                let mut x = n.wrapping_mul(0x9876_abcd).wrapping_add(0x01c1_2355);
                if reverse {
                    x = !x;
                }
                let y = (x ^ args[0]).wrapping_add(args[1]);
                input[lane * 4..lane * 4 + 4].copy_from_slice(&x.to_le_bytes());
                output[lane * 4..lane * 4 + 4].copy_from_slice(&y.to_le_bytes());
            }
            return (input, output);
        }
        let wide = |x: u16| f32::from_bits(u32::from(x) << 16);
        for lane in 0..128 {
            let i = rank * 128 + lane;
            let n = if reverse {
                self.rows as usize * 128 - 1 - i
            } else {
                i
            };
            let x = if self.sweep.is_some() || self.kernel == Bf16Copy {
                n as u16
            } else {
                bf16((((n * 37 + 13) % 1501) as i32 - 750) as f32 / 16.0)
            };
            let y = if self.sweep.is_some() || self.kernel == Bf16Copy {
                x
            } else {
                let sum = bf16(wide(x) + 1.25);
                if self.kernel == Bf16Add {
                    sum
                } else {
                    bf16(wide(sum).mul_add(-1.5, 0.0))
                }
            };
            input[lane * 2..lane * 2 + 2].copy_from_slice(&x.to_le_bytes());
            output[lane * 2..lane * 2 + 2].copy_from_slice(&y.to_le_bytes());
        }
        (input, output)
    }

    fn contents(&self, bytes: usize, reverse: bool) -> (Vec<u8>, Vec<u8>) {
        let mut initial = vec![if reverse { 0xda } else { 0xa5 }; bytes];
        let mut expected = initial.clone();
        let [a, b] = self.starts();
        for r in 0..self.rows as usize {
            let (input, output) = self.row(r, reverse);
            let (x, y) = (a + r * self.pitch[0], b + r * self.pitch[1]);
            initial[x..x + ROW].copy_from_slice(&input);
            expected[x..x + ROW].copy_from_slice(&input);
            expected[y..y + ROW].copy_from_slice(&output);
        }
        (initial, expected)
    }

    fn check(&self, got: Vec<u8>, expected: &[u8], reverse: bool) -> Result<()> {
        if got.len() != expected.len() {
            return Err("wrong readback size".into());
        }
        let compare = |from: usize, to: usize| -> Result<()> {
            if let Some(delta) = got[from..to]
                .iter()
                .zip(&expected[from..to])
                .position(|(a, b)| a != b)
            {
                let at = from + delta;
                return Err(format!(
                    "{:?} at byte {at} got {} expected {}",
                    self.kernel, got[at], expected[at]
                )
                .into());
            }
            Ok(())
        };
        let mut checked = 0;
        if let Some(i) = self.sweep {
            let mut raw = Vec::with_capacity(self.rows as usize * ROW);
            for r in 0..self.rows as usize {
                let offset = self.starts()[1] + r * self.pitch[1];
                // Only active output bytes enter the digest. Compare every
                // input byte, gap and guard directly, leaving readback intact.
                compare(checked, offset)?;
                raw.extend_from_slice(&got[offset..offset + ROW]);
                checked = offset + ROW;
            }
            if reverse {
                raw.reverse();
                for word in raw.chunks_exact_mut(2) {
                    word.swap(0, 1);
                }
            }
            let hash: String = sha256(&raw).iter().map(|v| format!("{v:02x}")).collect();
            if hash != DIGESTS[i][usize::from(self.kernel == Bf16AddMul)] {
                return Err(
                    format!("{:?} BF16 sweep {i} digest mismatch {hash}", self.kernel).into(),
                );
            }
        }
        compare(checked, got.len())
    }

    fn run(&self, ctx: &mut TpcContext, kernel: &Authenticated<'_>, timed: bool) -> Result<()> {
        const WARM: usize = 7;
        const SAMPLES: usize = 101;
        let (whole, tensors) = self.layout(ctx.data())?;
        let before = ctx.completions()[0];
        let mut samples = Vec::new();
        {
            let mut job = ctx.prepare(kernel, &tensors, self.scalars(), self.grid())?;
            // Verify cold and resident work independently with different
            // inputs and poison. Read back inputs, outputs and all gaps.
            for reverse in [false, true] {
                let (initial, expected) = self.contents(whole.bytes() as usize, reverse);
                job.upload(whole, &initial)?;
                job.run()?;
                self.check(job.download(whole)?, &expected, reverse)?;
            }
            if timed {
                for _ in 0..WARM {
                    job.run()?;
                }
                let (initial, expected) = self.contents(whole.bytes() as usize, false);
                job.upload(whole, &initial)?;
                samples.reserve(SAMPLES);
                for _ in 0..SAMPLES {
                    samples.push(job.run()?);
                }
                self.check(job.download(whole)?, &expected, false)?;
            }
        }
        let launches = 2 + if timed { WARM + SAMPLES } else { 0 };
        if ctx.completions()[0] != before + launches as u64 {
            return Err("unexpected compute completion count".into());
        }
        if timed {
            samples.sort_unstable();
            let us = |d: Duration| d.as_secs_f64() * 1e6;
            println!(
                "rows={} samples={SAMPLES} median_us={:.3} p95_us={:.3} exact",
                self.rows,
                us(samples[SAMPLES / 2]),
                us(samples[95])
            );
        }
        Ok(())
    }
}

fn matrix(mut ctx: Option<&mut TpcContext>) -> Result<()> {
    let pool = Arena::hbm(0x1001_6000_5000_0000, 32 << 20)?.backing();
    let code = pool.subspan(0, KERNEL_BYTES)?;
    let data = pool.subspan(KERNEL_BYTES, pool.bytes() - KERNEL_BYTES)?;
    for kernel in [Bf16Add, Bf16AddMul, Bf16Copy, U32XorAdd] {
        for p in plans(kernel) {
            let text = p.emit()?;
            let auth = p.authenticate(Kernel::binary(&text)?)?;
            let exhaustive = matches!(kernel, Bf16Add | Bf16AddMul);
            let sweeps = if exhaustive { ARGS.len() } else { 1 };
            for i in 0..sweeps {
                let case = Case {
                    kernel,
                    rows: ALL,
                    pitch: [384, 512],
                    sweep: exhaustive.then_some(i),
                };
                let (_, tensors) = case.layout(data)?;
                for cache in [Cache::Prefetch, Cache::Resident] {
                    auth.launch(&[pool], code, &tensors, case.scalars(), case.grid(), cache)?;
                }
                if let Some(c) = ctx.as_deref_mut() {
                    println!("checking {p:?} sweep {i}");
                    case.run(c, &auth, false)?;
                }
            }
            println!("PASS {p:?} sweeps={sweeps} live={}", ctx.is_some());
        }
    }
    Ok(())
}

/// Verify all native pins and prepare the matrix offline, without SCAL.
pub fn native_check() -> Result<()> {
    matrix(None)
}

/// Cold and warm launches with guards, under an exclusive card lease.
pub fn native_tpc(single: bool) -> Result<()> {
    if single {
        let plan = Plan {
            kernel: Bf16Add,
            unroll: 1,
        };
        let text = plan.emit()?;
        let auth = plan.authenticate(Kernel::binary(&text)?)?;
        if auth.digest() != BF16_ADD.text_sha384 {
            return Err("single control differs from BF16_ADD".into());
        }
        let mut ctx = TpcContext::open()?;
        Case {
            kernel: plan.kernel,
            rows: 24,
            pitch: [384, 512],
            sweep: None,
        }
        .run(&mut ctx, &auth, false)?;
        return ctx.close();
    }
    native_check()?;
    // Keep a fresh immutable 64 KiB instruction window per job.
    let mut ctx = TpcContext::with_shared(4 << 20)?;
    matrix(Some(&mut ctx))?;
    ctx.close()
}

// Optional dense-only compiler control from tpc/build-add-mul.sh.
const FUSED: KernelSpec<'static> = KernelSpec {
    text_sha384: [
        0x5b, 0x7c, 0x79, 0x04, 0x4b, 0xeb, 0x7e, 0x3c, 0xef, 0xe0, 0x68, 0x3f, 0x6f, 0x7c, 0x79,
        0x12, 0xe4, 0xb8, 0x26, 0x78, 0xda, 0xde, 0xcf, 0x88, 0x50, 0x63, 0x1c, 0x37, 0x2b, 0xe1,
        0x48, 0x31, 0xa7, 0x48, 0xf8, 0x05, 0xf1, 0xe5, 0xc0, 0x10, 0xd1, 0xf2, 0xc6, 0x53, 0x50,
        0x01, 0xbe, 0x9e,
    ],
    scalar_words: 2,
    validate: |t, s, space| {
        let [bias, scale] = s else {
            return Err(packets::PacketError::Length);
        };
        (BF16_ADD.validate)(t, &[*bias], space)?;
        (BF16_ADD.validate)(t, &[*scale], space)
    },
    ..BF16_ADD
};

/// Compare exact, resident, singly drained submissions with optional pinned
/// compiler controls. Reverse the order on a separate lease to check bias.
/// Without files, use the byte-identical one-row images generated here.
pub fn native_bench(paths: Option<(&Path, &Path)>, reverse: bool) -> Result<()> {
    let (a, b, label) = if let Some((add, fused)) = paths {
        (fs::read(add)?, fs::read(fused)?, "compiler")
    } else {
        let reference = |kernel| Plan { kernel, unroll: 1 }.emit();
        (reference(Bf16Add)?, reference(Bf16AddMul)?, "control")
    };
    let controls = [
        (Bf16Add, BF16_ADD.authenticate(Kernel::binary(&a)?)?),
        (Bf16AddMul, FUSED.authenticate(Kernel::binary(&b)?)?),
    ];
    if controls.iter().any(|(_, k)| k.needs_h6()) {
        return Err("unexpected control state".into());
    }
    native_check()?;
    let mut ctx = TpcContext::with_shared(4 << 20)?;
    for (kernel, control) in controls {
        // Check the independent simulator digests on this device first.
        for i in 0..ARGS.len() {
            Case {
                kernel,
                rows: ALL,
                pitch: [ROW; 2],
                sweep: Some(i),
            }
            .run(&mut ctx, &control, false)?;
        }
        let mut order: Vec<_> = std::iter::once(None)
            .chain(plans(kernel).map(Some))
            .collect();
        if reverse {
            order.reverse();
        }
        for rows in [192, 1536, 12288, 49152] {
            let case = Case {
                kernel,
                rows,
                pitch: [ROW; 2],
                sweep: None,
            };
            for &variant in &order {
                if let Some(p) = variant {
                    let text = p.emit()?;
                    let auth = p.authenticate(Kernel::binary(&text)?)?;
                    print!("BENCH {kernel:?} u{} ", p.unroll);
                    case.run(&mut ctx, &auth, true)?;
                } else {
                    print!("BENCH {kernel:?} {label} ");
                    case.run(&mut ctx, &control, true)?;
                }
            }
        }
    }
    ctx.close()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_preflight_without_a_device() {
        native_check().unwrap();
    }

    #[test]
    fn independent_control_pins_and_buffer_detection() {
        for (kernel, spec) in [(Bf16Add, BF16_ADD), (Bf16AddMul, FUSED)] {
            let plan = Plan { kernel, unroll: 1 };
            let bytes = plan.emit().unwrap();
            spec.authenticate(Kernel::binary(&bytes).unwrap()).unwrap();
            let case = Case {
                kernel,
                rows: 24,
                pitch: [384, 512],
                sweep: None,
            };
            let pool = Arena::hbm(0x1001_6000_5000_0000, 1 << 20)
                .unwrap()
                .backing();
            let (whole, _) = case.layout(pool).unwrap();
            let (input, correct) = case.contents(whole.bytes() as usize, false);
            assert!(case.check(input, &correct, false).is_err());
            case.check(correct.clone(), &correct, false).unwrap();
            let [x, y] = case.starts();
            for at in [0, x, x + ROW, y - 1, y, y + ROW, correct.len() - 1] {
                let mut got = correct.clone();
                got[at] ^= 1;
                assert!(case.check(got, &correct, false).is_err());
            }
        }
    }

    #[test]
    fn fixed_and_dynamic_copy_fixture_admission() {
        for plan in plans(Bf16Copy) {
            let mut bytes = plan.emit().unwrap();
            let auth = plan.authenticate(Kernel::binary(&bytes).unwrap()).unwrap();
            assert_eq!(copy_fixture(&bytes, false).unwrap(), auth.image());
            assert_eq!(copy_fixture(&bytes, true).is_ok(), plan.unroll == 1);
            bytes[4] ^= 1;
            assert!(copy_fixture(&bytes, false).is_err());
        }
        for plan in plans(Bf16Add) {
            assert!(copy_fixture(&plan.emit().unwrap(), false).is_err());
        }
    }
}
