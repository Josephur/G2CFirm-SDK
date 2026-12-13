// SPDX-License-Identifier: MIT OR Apache-2.0
//! Same route offsets, guarded arithmetic and changing inputs as the
//! mixed train and independent sweeps. Both arms use G2R1 readback.
use super::*;
use crate::runtime::dag::fast_sync::Benchmark;

pub(super) fn compare(
    s: &mut DagSession,
    f: &mut Fixture<'_>,
    initial: &[u8],
    n: usize,
    reverse: bool,
) -> Result<()> {
    let poison = vec![POISON; f.scratch.bytes() as usize];
    for independent in [reverse, !reverse] {
        f.independent = independent;
        f.fusion = independent;
        let (chains, pairs) = if independent {
            (n.div_ceil(2), n / 2)
        } else {
            (0, 0)
        };
        println!("COMPACT stages={n} chains={chains} pairs={pairs} independent={independent}");
        Benchmark {
            independent,
            reverse,
            timed: n > 1,
            workers: 2 * (5 * n - chains) + 24 * (3 * n + pairs),
            stock: 3 * n as u32,
            routed: 16 * n as u32,
        }
        .compare(
            s,
            |b| f.bind(b, n),
            |seed| {
                let values: Vec<_> = (0..SIZE)
                    .map(|i| ((i * 7 + seed) % 32) as i32 + 1)
                    .collect();
                let input: Vec<_> = values.iter().flat_map(|&v| bf16_exact_i32(v)).collect();
                (source(seed as u32), values, input)
            },
            |s, (src, _, input)| {
                s.upload(f.writer.routes, initial)?;
                s.upload(f.writer.source, &encode_slots(src))?;
                s.upload(f.input, input)?;
                s.upload(f.scratch, &poison)
            },
            |s, (src, values, input)| {
                f.check(s, n, src, values)?;
                if s.download(f.input)? != *input {
                    return Err("Compact input changed".into());
                }
                Ok(())
            },
        )?;
    }
    Ok(())
}
