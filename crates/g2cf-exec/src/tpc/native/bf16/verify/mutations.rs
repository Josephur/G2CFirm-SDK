// SPDX-License-Identifier: MIT OR Apache-2.0
//! Slow offline check for a faulty emitter. Change the instruction bytes
//! AND the corresponding lowering together. This prevents matching the
//! lowering or checking a digest from hiding an incomplete semantic proof.
use super::{Bundle, Code, Report, Result, split};

fn issue(code: &mut Code, setup: bool, index: usize) -> &mut Bundle {
    if setup {
        &mut code.constants[index]
    } else {
        &mut code.body[index]
    }
}

/// Flip each bit of the constant setup and loop body, including packed
/// and full-width issues. Keep the entry, loop bounds and tail fixed.
pub(in crate::tpc::native) fn sweep(
    name: &str,
    mut code: Code,
    mut text: Vec<u8>,
    verify: impl Fn(&Code, &[u8]) -> Result<Report>,
) -> usize {
    verify(&code, &text).unwrap();
    let pc = text.chunks_exact(32).position(|w| w[0] == 0x88).unwrap();
    let mut attempts = 0;
    for (words, setup) in [(0..pc, true), (pc + 2..text.len() / 32 - 5, false)] {
        let skip = if setup { code.range.len() } else { 0 };
        let mut cursor = 0;
        for word in words {
            let start = word * 32;
            let raw = split(&text[start..start + 32]).unwrap();
            let width = 256 / raw.len();
            for (half, entry) in raw.iter().enumerate() {
                cursor += 1;
                if cursor <= skip {
                    continue;
                }
                let index = cursor - skip - 1;
                let original = *issue(&mut code, setup, index);
                assert_eq!(entry.parse().unwrap(), original);
                for bit in half * width..(half + 1) * width {
                    attempts += 1;
                    let byte = start + bit / 8;
                    let mask = 1 << (bit % 8);
                    text[byte] ^= mask;
                    // A changed issue count already fails the loop geometry.
                    // Every still-decodable issue must fail a later check.
                    if let Some(changed) = split(&text[start..start + 32])
                        .ok()
                        .filter(|candidate| candidate.len() == raw.len())
                        .and_then(|candidate| candidate[half].parse().ok())
                    {
                        *issue(&mut code, setup, index) = changed;
                        assert!(
                            verify(&code, &text).is_err(),
                            "{name} word {word} bit {bit} accepted {original:?} -> {changed:?}"
                        );
                    }
                    text[byte] ^= mask;
                }
                *issue(&mut code, setup, index) = original;
            }
        }
        let expected = if setup {
            code.constants.len()
        } else {
            code.body.len()
        };
        assert_eq!(cursor, skip + expected);
    }
    attempts
}
