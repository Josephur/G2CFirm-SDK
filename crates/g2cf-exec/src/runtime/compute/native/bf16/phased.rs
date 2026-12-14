// SPDX-License-Identifier: MIT OR Apache-2.0
//! Explicit qualification of the two phased activation schedules.
use super::*;

fn pair(trial: Trial) -> Result<Case> {
    Case::load(trial, vec![Arm::Native(4), Arm::Phased], None)
}

fn pitched(op: Operation) -> Result<Case> {
    pair(Trial {
        op,
        lanes: 128,
        rows: 512,
        pitched: true,
    })
}

fn dense() -> Result<Vec<Case>> {
    controls::benchmarks()
        .into_iter()
        .filter(|(t, _)| matches!(t.op, Silu | SiluMul) && t.rows > 512)
        .map(|(t, _)| pair(t))
        .collect()
}

/// Authenticate both sides and check both cache descriptors without a device.
pub fn audit(table: Option<&Path>) -> Result<()> {
    if let Some(path) = table {
        coefficients(path, &mut Vec::new())?;
    }
    for op in [Silu, SiluMul] {
        pitched(op)?;
    }
    let cases = dense()?;
    println!(
        "PASS offline phased sweeps=2 dense={} H6={}",
        cases.len(),
        table.is_some()
    );
    Ok(())
}

/// Run the qualified four-row image first, then the phased eight-row image.
/// Check every BF16 encoding on both cache paths in the original pitched view.
pub fn smoke(op: Operation, table: &Path) -> Result<()> {
    live(vec![pitched(op)?], Some(table), false)
}

/// Compare with the standard four-row images on both dense extents.
pub fn benchmark(table: &Path, reverse: bool) -> Result<()> {
    timed_comparison(dense()?, table, reverse)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phased_qualification_arms_have_distinct_contracts() {
        audit(None).unwrap();
        assert!(pitched(Sum).is_err());
        assert!(pitched(RmsNorm).is_err());
        for op in [Silu, SiluMul] {
            let case = pitched(op).unwrap();
            assert_eq!(case.trial.space(), grid(512, 24));
            let [(Arm::Native(4), reference), (Arm::Phased, candidate)] = &case.arms[..] else {
                panic!("expected the qualified four-row image first")
            };
            assert!(Arm::Native(4).auth(case.trial, candidate).is_err());
            assert!(Arm::Phased.auth(case.trial, reference).is_err());
            assert!(Arm::Native(8).auth(case.trial, candidate).is_err());
            let other = if op == Silu { SiluMul } else { Silu };
            assert!(
                Arm::Phased
                    .auth(
                        Trial {
                            op: other,
                            ..case.trial
                        },
                        candidate
                    )
                    .is_err()
            );
        }
        let shapes: Vec<_> = dense()
            .unwrap()
            .into_iter()
            .map(|case| {
                let t = case.trial;
                assert!(!t.pitched);
                (t.op, t.rows, t.space().box_size[1])
            })
            .collect();
        assert_eq!(
            shapes,
            [
                (Silu, 6144, 256),
                (Silu, 49_152, 2048),
                (SiluMul, 6144, 256),
                (SiluMul, 36_864, 1536)
            ]
        );
    }
}
