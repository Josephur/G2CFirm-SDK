// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bitwise storage and SRF qualification. No conversion or floating-point
//! arithmetic is inferred from a matching storage format.
use super::*;
use crate::{
    kernel::Kernel,
    packets::PacketError,
    tpc::{
        Authenticated, Element, IndexSpace, KernelSpec, Operand, Refresh, Scalars, Tensor,
        TypedBinding, TypedPlan,
    },
};
use std::fmt;

pub(super) const STRIDE: u64 = 12288;
const PITCH: [u64; 2] = [384, 512];
const ROWS: u32 = 24;
const U32_IO: [Operand; 2] = [Operand::Input(Element::U32), Operand::Output(Element::U32)];

fn arguments<const X: u32, const Y: u32>(
    t: &[Tensor],
    s: &[u32],
    space: &IndexSpace,
) -> std::result::Result<(), PacketError> {
    let expected = IndexSpace {
        base: [0; 5],
        grid: [1, ROWS, 1, 1, 1],
        box_size: [1; 5],
        first_tpc: 0,
    };
    if *space != expected || s.len() != 2 || t.len() != 2 {
        return Err(PacketError::Job);
    }
    for ((view, width), pitch) in t.iter().zip([X, Y]).zip(PITCH) {
        if view.size != [256 / width, ROWS, 1, 1, 1]
            || view.stride != [1, pitch as u32 / width, 0, 0, 0]
        {
            return Err(PacketError::Job);
        }
    }
    Ok(())
}

fn authenticate<'a>(text: &'a [u8], operands: &'a [Operand; 2]) -> Result<Authenticated<'a>> {
    let [Operand::Input(x), Operand::Output(y)] = *operands else {
        return Err("unexpected transform operand order".into());
    };
    let mut spec = KernelSpec {
        text_sha384: [
            0xc2, 0xbf, 0x3a, 0xad, 0x0f, 0x52, 0xbc, 0x01, 0xc6, 0xef, 0xe3, 0xcc, 0x67, 0x3f,
            0xe6, 0xe3, 0xfe, 0xac, 0xdd, 0x7a, 0x12, 0x5c, 0xdc, 0x5a, 0xbc, 0x3d, 0xc4, 0x0e,
            0x9c, 0xee, 0x6e, 0xf8, 0xb0, 0x67, 0x13, 0xe1, 0x19, 0xf5, 0x9d, 0x7e, 0x9d, 0x58,
            0xed, 0xf5, 0xf4, 0xa7, 0xac, 0x8f,
        ],
        operands,
        scalar_words: 2,
        validate: match (x.bytes(), y.bytes()) {
            (1, 1) => arguments::<1, 1>,
            (2, 2) => arguments::<2, 2>,
            (4, 4) => arguments::<4, 4>,
            (1, 4) => arguments::<1, 4>,
            _ => return Err("unqualified transform storage pair".into()),
        },
    };
    // A one-row native XOR/add has the same 256-byte accesses and two
    // scalar arguments. Retain this fixture's stricter layout checks,
    // including its explicit storage reinterpretation pairs.
    if g2cf_proto::crypto::sha384(text) != spec.text_sha384 {
        let plan = crate::tpc::native::Plan {
            kernel: crate::tpc::native::Pointwise::U32XorAdd,
            unroll: 1,
        };
        let k = plan.authenticate(Kernel::binary(text)?)?;
        spec.text_sha384 = k.digest();
    }
    let k = spec.authenticate(Kernel::binary(text)?)?;
    if k.needs_h6() || k.small_vlm() {
        return Err("unexpected transform state requirement".into());
    }
    Ok(k)
}

fn scalars(n: u32) -> [u32; 2] {
    // Vary either argument independently. Include unchanged cells, wraps
    // and an identical adjacent pair to exercise skipped writes.
    [
        0x812e_fff1 ^ (n / 2).wrapping_mul(0x82f3_597b),
        0xffff_f567u32.wrapping_add((n / 3).wrapping_mul(0x2217_74a1)),
    ]
}

pub(super) fn fill(n: u64, source: &mut [u8], expected: &mut [u8]) {
    let [mask, bias] = scalars(n as u32);
    for rank in 0..u64::from(ROWS) {
        for lane in 0..64 {
            let [src, dst] =
                PITCH.map(|pitch| (n * STRIDE + body::PAD + rank * pitch + lane * 4) as usize);
            let x = (src as u32 / 4)
                .wrapping_mul(0x9876_abcd)
                .wrapping_add(0x01c1_2355);
            let y = (x ^ mask).wrapping_add(bias);
            source[src..src + 4].copy_from_slice(&x.to_le_bytes());
            expected[dst..dst + 4].copy_from_slice(&y.to_le_bytes());
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Variant<'a> {
    text: &'a [u8],
    formats: [Element; 2],
    refresh: Refresh,
}

impl fmt::Display for Variant<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "TYPED input={:?} output={:?} refresh={:?}",
            self.formats[0], self.formats[1], self.refresh
        )
    }
}

impl Variant<'_> {
    pub(super) fn page(
        self,
        seq: u32,
        repeat: u32,
        pool: Span,
        code: Span,
        ecb: u32,
        buffers: [Span; 2],
    ) -> Result<Vec<u8>> {
        let ops = [
            Operand::Input(self.formats[0]),
            Operand::Output(self.formats[1]),
        ];
        let k = authenticate(self.text, &ops)?;
        let binding = |i: usize| -> Result<TypedBinding> {
            let b = self.formats[i].bytes() as u32;
            let buf = buffers[i];
            Ok(TypedBinding {
                tensor: Tensor {
                    buffer: buf.subspan(
                        body::PAD,
                        buf.bytes().checked_sub(body::PAD).ok_or("short operand")?,
                    )?,
                    size: [256 / b, ROWS, 1, 1, 1],
                    stride: [1, PITCH[i] as u32 / b, 0, 0, 0],
                },
                step: STRIDE as u32,
            })
        };
        let args: Vec<_> = (0..repeat).flat_map(scalars).collect();
        let plan = TypedPlan {
            grid: [1; 5],
            split: 1,
            ecb,
            completion: Some(ID + 1),
            hbm: Some(pool),
            sram: None,
            code,
            bindings: &[binding(0)?, binding(1)?],
            repeat,
            scalars: Scalars::PerDispatch {
                width: 2,
                words: &args,
            },
            refresh: self.refresh,
        };
        Ok(bytes(&plan.encode(&k, seq)?))
    }
}

pub(super) fn cases(text: &[u8], trial: MixedTrial) -> Vec<(Case, Option<Variant<'_>>)> {
    use Element::*;
    use Refresh::*;
    let mut out = Vec::new();
    let mut push = |case, formats, refresh| {
        out.push((
            case,
            Some(Variant {
                text,
                formats,
                refresh,
            }),
        ))
    };
    match trial {
        MixedTrial::Single => push(Case::bounded(1, 1), [U32; 2], Full),
        MixedTrial::Short => {
            for f in [U32, F32, Fp8_143] {
                for r in [Full, Resident] {
                    push(Case::bounded(8, 8), [f; 2], r);
                }
            }
        }
        MixedTrial::Wrap => {
            for r in [Full, Resident] {
                push(Case::bounded(64, 64), [Fp8_143, U32], r);
            }
        }
        MixedTrial::Stress => {
            for i in 0..126 {
                push(
                    Case::bounded(64, 64),
                    [U32; 2],
                    if i % 2 == 0 { Full } else { Resident },
                );
            }
        }
        MixedTrial::Full { reverse } => {
            // Warm both paths, then take paired samples across every code.
            for r in [Full, Resident] {
                push(Case::bounded(8, 8), [U32; 2], r);
            }
            for pair in [U32, F32, Fp8_143, Fp8_152, Bf16, F16, I32, I16, U16, U8, I8]
                .map(|e| [e; 2])
                .into_iter()
                .chain([[Fp8_143, U32]])
            {
                let mut order = [Full, Resident];
                if reverse {
                    order.reverse();
                }
                for r in order {
                    push(Case::bounded(64, 64), pair, r);
                }
            }
            push(
                Case {
                    eos_at: 5,
                    ..Case::bounded(16, 16)
                },
                [U32; 2],
                Resident,
            );
            push(
                Case {
                    stop_at: 9,
                    ..Case::bounded(64, 3)
                },
                [F32; 2],
                Resident,
            );
        }
    }
    out
}

/// Without acquiring a device, check all four image pins, local libraries,
/// kernel digest and instruction policy, and encode every full trial.
pub fn typed_tpc_preflight(path: &Path) -> Result<()> {
    let text = fs::read(path)?;
    validate_environment(Images::MixedTyped)?;
    drop(libraries()?);
    let mut arena = Arena::hbm(0x1001_6000_5000_0000, 8 << 20)?;
    let page = arena.persistent(PAGE, PAGE)?;
    let code = arena.persistent(crate::tpc::KERNEL_BYTES, crate::tpc::KERNEL_BYTES)?;
    let n = u64::from(abi::SLOTS) * STRIDE;
    let pool = arena.persistent(2 * n, PAGE)?;
    for (i, (case, v)) in cases(&text, MixedTrial::Full { reverse: false })
        .into_iter()
        .enumerate()
    {
        let image = v.ok_or("missing typed variant")?.page(
            i as u32 + 1,
            case.limit,
            pool,
            code,
            page.address() as u32,
            [pool.subspan(0, n)?, pool.subspan(n, n)?],
        )?;
        if image.len() != PAGE as usize {
            return Err("wrong TPC page length".into());
        }
    }
    println!("PASS typed images, kernel contract and all storage formats offline");
    Ok(())
}

/// Run the fixed, synthetic mode 4 qualification under an exclusive owner.
/// Use an authenticated raw transform text and private, pinned images.
pub fn typed_tpc(path: &Path, trial: MixedTrial) -> Result<()> {
    let text = fs::read(path)?;
    let kernel = authenticate(&text, &U32_IO)?;
    run(
        false,
        Some(Work {
            kernel,
            trial,
            typed: Some(&text),
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tpc::native::{Plan, Pointwise};

    #[test]
    fn typed_control_accepts_only_one_row_xor_add() {
        for kernel in [Pointwise::U32XorAdd, Pointwise::Bf16AddMul] {
            for unroll in [1, 2, 4, 8] {
                let mut text = Plan { kernel, unroll }.emit().unwrap();
                assert_eq!(
                    authenticate(&text, &U32_IO).is_ok(),
                    kernel == Pointwise::U32XorAdd && unroll == 1
                );
                text[0] ^= 1;
                assert!(authenticate(&text, &U32_IO).is_err());
            }
        }
    }
}
