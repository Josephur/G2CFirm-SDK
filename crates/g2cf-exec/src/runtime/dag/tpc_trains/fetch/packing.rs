// SPDX-License-Identifier: MIT OR Apache-2.0
//! Counterbalance automatic placement against three individually staged texts.
use super::*;
use crate::tpc::{KernelSpec, WindowPacking};

/// Compare a layout selected from the actual ordered list with separate
/// entries. The padded case leaves space for just two programs per window.
pub fn tpc_packing_sweep(add: &Path, route: &Path, sub: &Path, reverse: bool) -> Result<()> {
    let mut texts = [fs::read(sub)?, fs::read(route)?, fs::read(add)?];
    let specs = [sub_spec(), U32_ROUTE, BF16_ADD];
    for (text, spec) in texts.iter().zip(specs) {
        spec.authenticate(Kernel::binary(text)?)?;
    }

    let mut s = DagSession::open(DagConfig::default())?;
    let rows = s.alloc_hbm(((N + 2) * PITCH) as u64)?;
    for padded in [false, true] {
        if padded {
            // Zero-extend the pinned programs equally in both arms. No
            // instruction or reachable branch is added to the fixture.
            for text in &mut texts {
                if text.len() > 12 * 1024 {
                    return Err("unexpected packing fixture size".into());
                }
                text.resize(12 * 1024, 0);
            }
        }
        let inputs = texts
            .iter()
            .zip(specs)
            .map(|(text, spec)| {
                KernelSpec {
                    text_sha384: sha384(text),
                    ..spec
                }
                .authenticate(Kernel::binary(text)?)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let [sub, route, add] = inputs.as_slice() else {
            return Err("missing packing fixture".into());
        };
        let profile = GROW_HEIGHTS
            .iter()
            .enumerate()
            .map(|(i, h)| {
                let entry = if i == 0 {
                    0
                } else if i % 2 == 1 {
                    1
                } else {
                    2
                };
                (entry, ROWS.div_ceil(*h))
            })
            .collect::<Vec<_>>();
        let windows = KernelWindow::pack(
            &[sub, route, add],
            &[profile.as_slice(); 3],
            WindowPacking::Uniform32,
        )?;
        let [(ids, window)] = windows.as_slice() else {
            return Err("unexpected packing group count".into());
        };
        let expect: &[usize] = if padded { &[1, 2] } else { &[0, 1, 2] };
        if ids.as_slice() != expect {
            return Err("unexpected kernel placement".into());
        }
        let offsets = ids
            .iter()
            .map(|&i| window.offset_of(&inputs[i]))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let (x, y, z) = (
            s.stage_kernel(add)?,
            s.stage_kernel(route)?,
            s.stage_kernel(sub)?,
        );
        let separate = Fixture {
            kernels: [(x, add), (y, route)],
            rows,
            alternate: true,
        };
        let (a, r) = (window.entry(add)?, window.entry(route)?);
        let slot = s.stage_kernel(&a)?;
        let packed = Fixture {
            kernels: [(slot, &a), (slot, &r)],
            rows,
            alternate: true,
        };
        let primer = (!padded).then(|| window.entry(sub)).transpose()?;
        let first = primer.as_ref().map_or((z, sub), |k| (slot, k));
        println!("TPC packing padded={padded} members={ids:?} offsets={offsets:?}");
        EntryComparison {
            arms: [&separate, &packed],
            labels: ["separate", "packed"],
            series: "PACK",
            primer: [Some((z, sub)), Some(first)],
            reverse,
        }
        .run(&mut s, Grid::Grow)?;
        for (code, kernel) in [(x, add), (y, route), (z, sub), (slot, &a)] {
            s.check_kernel_image(code, &kernel.image())?;
        }
        println!("PASS TPC packing CG {:?}", s.completions());
    }
    s.close()
}
