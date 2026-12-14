// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bench-only compiler controls. The two historical fixtures keep their
//! original validators. Other images admit only their audited dense cases.
use super::*;
use crate::{
    packets::PacketError,
    runtime::compute::{bf16_silu, vlm},
    tpc::{
        Element::{Bf16, F32},
        KernelSpec,
        Operand::{Input, Output},
        ValidateArgs, native,
    },
};

const PINS: &str = include_str!("../../../../../tpc/bf16-controls.sha384");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Arm {
    Native(u8),
    Interleaved,
    Phased,
    Compiler(u8),
    Keep,
    Legacy,
}

fn dense<const K: u32, const STEP: u32, const REDUCE: bool>(
    tensors: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> std::result::Result<(), PacketError> {
    let rows = space.grid[1];
    let allowed = match (K, REDUCE) {
        (128, true) => rows == 49_152,
        (2048, true) => matches!(rows, 192 | 6144),
        (2048, false) => matches!(rows, 4 | 192 | 2304) && scalars == [EPS.to_bits()],
        (128, false) => matches!(rows, 6144 | 36_864 | 49_152),
        _ => false,
    };
    if !allowed
        || *space != grid(rows, rows.div_ceil(24))
        || !rows.is_multiple_of(STEP)
        || !space.box_size[1].is_multiple_of(STEP)
    {
        return Err(PacketError::Job);
    }
    for (i, t) in tensors.iter().enumerate() {
        let width = if REDUCE && i == 1 { 64 } else { K };
        if *t != Tensor::dense(t.buffer, &[width, rows])? {
            return Err(PacketError::Job);
        }
    }
    Ok(())
}

impl Arm {
    fn name(self, trial: Trial) -> Result<String> {
        let op = match (self, trial.op) {
            (Self::Legacy, Silu) => return Ok("bf16-silu.bin".into()),
            (Self::Legacy, RmsNorm) => return Ok("vlm-rmsnorm.bin".into()),
            (Self::Keep, RmsNorm) => "keep",
            (Self::Compiler(_), Sum) => "sum",
            (Self::Compiler(_), SumSquares) => "squares",
            (Self::Compiler(_), RmsNorm) => "rms",
            (Self::Compiler(_), Silu) => "silu",
            (Self::Compiler(_), SiluMul) => "silu-mul",
            _ => return Err("unknown comparison arm".into()),
        };
        let step = self.step();
        Ok(format!("{op}-{}-{step}.bin", trial.lanes))
    }

    fn step(self) -> u8 {
        match self {
            Self::Native(n) | Self::Compiler(n) => n,
            Self::Interleaved => Image::InterleavedSiluMul4.plan().unroll,
            Self::Phased => Image::PhasedSilu8.plan().unroll,
            Self::Keep | Self::Legacy => 1,
        }
    }

    fn native(self, trial: Trial) -> Result<Option<Image>> {
        let image = match self {
            Self::Native(n) => Image::Standard(trial.plan(n)),
            Self::Interleaved => Image::InterleavedSiluMul4,
            Self::Phased => match trial.op {
                Silu => Image::PhasedSilu8,
                SiluMul => Image::PhasedSiluMul8,
                _ => return Err("unknown phased activation".into()),
            },
            _ => return Ok(None),
        };
        if image.plan() != trial.plan(self.step()) {
            return Err("wrong native comparison plan".into());
        }
        Ok(Some(image))
    }

    pub(super) fn text(self, trial: Trial, files: Option<&Path>) -> Result<Vec<u8>> {
        if let Some(image) = self.native(trial)? {
            return Ok(image.emit()?);
        }
        let path = files
            .ok_or("missing controls directory")?
            .join(self.name(trial)?);
        let mut bytes = Vec::new();
        use std::io::Read;
        fs::File::open(path)?
            .take(KERNEL_BYTES + 1)
            .read_to_end(&mut bytes)?;
        Ok(bytes)
    }

    pub(super) fn auth(self, trial: Trial, text: &[u8]) -> Result<Authenticated<'_>> {
        let image = Kernel::binary(text)?;
        if let Some(native) = self.native(trial)? {
            return Ok(native.authenticate(image)?);
        }
        match (self, trial.op) {
            (Self::Legacy, Silu) => return Ok(bf16_silu::SPEC.authenticate(image)?),
            (Self::Legacy, RmsNorm) => return vlm::authenticate_vlm_rmsnorm(text),
            _ => (),
        }
        let operands: &[_] = match trial.op {
            Sum | SumSquares => &[Input(Bf16), Output(F32)],
            Silu => &[Input(Bf16), Output(Bf16)],
            RmsNorm | SiluMul => &[Input(Bf16), Input(Bf16), Output(Bf16)],
        };
        let validate: ValidateArgs = match (trial.op, trial.lanes, self.step()) {
            (Sum | SumSquares, 128, 4) => dense::<128, 4, true>,
            (Sum | SumSquares, 128, 8) => dense::<128, 8, true>,
            (Sum | SumSquares, 128, 16) => dense::<128, 16, true>,
            (Sum | SumSquares, 2048, 1) => dense::<2048, 1, true>,
            (Sum | SumSquares, 2048, 4) => dense::<2048, 4, true>,
            (Sum | SumSquares, 2048, 8) => dense::<2048, 8, true>,
            (RmsNorm, 2048, 1) => dense::<2048, 1, false>,
            (Silu | SiluMul, 128, 4) => dense::<128, 4, false>,
            (Silu | SiluMul, 128, 8) => dense::<128, 8, false>,
            _ => return Err("unqualified comparison".into()),
        };
        let spec = KernelSpec {
            text_sha384: native::pin(PINS, &self.name(trial)?)?,
            operands,
            scalar_words: trial.scalars().len(),
            validate,
        };
        Ok(spec.authenticate(image)?)
    }
}

pub(super) fn benchmarks() -> Vec<(Trial, Vec<Arm>)> {
    use Arm::*;
    let mut cases = Vec::new();
    let mut add = |op, lanes, rows, arms| {
        cases.push((
            Trial {
                op,
                lanes,
                rows,
                pitched: false,
            },
            arms,
        ));
    };
    for op in [Sum, SumSquares] {
        add(
            op,
            128,
            49_152,
            vec![Compiler(4), Compiler(8), Compiler(16), Native(4), Native(8)],
        );
        for rows in [192, 6144] {
            add(
                op,
                2048,
                rows,
                vec![
                    Compiler(1),
                    Compiler(4),
                    Compiler(8),
                    Native(1),
                    Native(4),
                    Native(8),
                ],
            );
        }
    }
    add(RmsNorm, 2048, 4, vec![Legacy, Compiler(1), Keep, Native(1)]);
    for rows in [192, 2304] {
        add(RmsNorm, 2048, rows, vec![Compiler(1), Keep, Native(1)]);
    }
    // Preserve the exact 512-row, 22-row-box contract of the original.
    add(Silu, 128, 512, vec![Legacy, Native(1), Native(2)]);
    for op in [Silu, SiluMul] {
        for rows in [6144, if op == Silu { 49_152 } else { 36_864 }] {
            add(op, 128, rows, vec![Compiler(4), Compiler(8), Native(4)]);
        }
    }
    cases
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn interleaved_arm_is_exclusive_to_the_gated_contract() {
        let arm = Arm::Interleaved;
        let sweep = interleaved_sweep().unwrap();
        assert_eq!(sweep.trial.space(), grid(512, 24));
        assert_eq!(sweep.arms.len(), 1);
        let (chosen, text) = &sweep.arms[0];
        assert_eq!(*chosen, arm);
        assert!(Arm::Native(4).auth(sweep.trial, text).is_err());
        let wrong = Trial {
            op: Silu,
            ..sweep.trial
        };
        assert!(arm.text(wrong, None).is_err());
        assert!(arm.auth(wrong, text).is_err());
        let mut shapes = Vec::new();
        for (trial, arms) in benchmarks().into_iter().filter(|(t, _)| t.op == SiluMul) {
            assert_eq!(arms, [Arm::Compiler(4), Arm::Compiler(8), Arm::Native(4)]);
            shapes.push((trial.rows, trial.space().box_size[1]));
            trial.audit(&arm.auth(trial, text).unwrap()).unwrap();
            for other in arms {
                assert!(other.auth(trial, text).is_err());
            }
        }
        assert_eq!(shapes, [(6144, 256), (36_864, 1536)]);
    }

    #[test]
    fn every_optional_pin_is_used_and_independent_of_the_native_text() {
        let mut compared = BTreeSet::new();
        for (trial, arms) in benchmarks() {
            let unroll = arms
                .iter()
                .find_map(|a| match a {
                    Arm::Native(n) => Some(*n),
                    _ => None,
                })
                .unwrap();
            let text = trial.plan(unroll).emit().unwrap();
            for arm in arms {
                if matches!(arm, Arm::Native(_)) {
                    continue;
                }
                assert!(arm.auth(trial, &text).is_err());
                if arm != Arm::Legacy {
                    let name = arm.name(trial).unwrap();
                    native::pin(PINS, &name).unwrap();
                    compared.insert(name);
                }
            }
        }
        assert_eq!(compared.len(), 18);
        assert_eq!(compared.len(), PINS.lines().count());
    }

    #[test]
    fn compiler_comparisons_accept_only_dense_audited_shapes() {
        let data = Arena::hbm(0x1001_6000_5000_0000, 32 << 20)
            .unwrap()
            .backing();
        let t = Trial {
            op: SumSquares,
            lanes: 2048,
            rows: 192,
            pitched: false,
        };
        let test = |t: Trial| {
            let l = t.layout(data).unwrap();
            dense::<2048, 8, true>(&l.tensors, t.scalars(), &t.space()).is_ok()
        };
        assert!(test(t));
        assert!(!test(Trial { pitched: true, ..t }));
        assert!(!test(Trial { rows: 384, ..t }));
        let t = Trial { op: RmsNorm, ..t };
        let l = t.layout(data).unwrap();
        assert!(dense::<2048, 1, false>(&l.tensors, t.scalars(), &t.space()).is_ok());
        assert!(dense::<2048, 1, false>(&l.tensors, &[1.0f32.to_bits()], &t.space()).is_err());
        assert!(dense::<2048, 1, false>(&l.tensors, t.scalars(), &grid(t.rows, 16)).is_err());
    }
}
