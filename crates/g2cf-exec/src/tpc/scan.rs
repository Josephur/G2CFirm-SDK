// SPDX-License-Identifier: MIT OR Apache-2.0
//! Gaudi 2 Gen3 ALU/load and Gen4 store layouts. This is a
//! dependency scan of reviewed text, not a verifier for arbitrary TPC code.
use crate::packets::PacketError as Error;

fn arithmetic(bits: u128) -> Result<bool, Error> {
    let scalar = (bits >> 2) & 63;
    let vector = (bits >> 45) & 63;
    if !matches!(scalar, 0..=32 | 36..=40 | 52..=54 | 56 | 62..=63)
        || !matches!(vector, 0..=32 | 34..=56 | 62..=63)
        || (bits >> 92) & 15 != 0
    {
        return Err(Error::Job);
    }
    Ok(vector == 0x2f) // GET_LUT_ENTRY_AND_INTERVAL_START
}

fn memory(bits: u128, immediate: u32) -> Result<bool, Error> {
    let load = (bits >> 18) & 31;
    let store = (bits >> 61) & 31;
    if !matches!(store, 0 | 3..=13 | 17..=24 | 31) {
        return Err(Error::Job);
    }
    // ST_L uses SrcB for switches. Permit only the observed compiler
    // prologue's immediate MMIO target. Never allow a kernel to rebase LUTs.
    if store == 5 && (bits >> 53) & 1 != 0 && ((bits >> 45) & 255 != 0x7f || immediate != 0x538) {
        return Err(Error::Job);
    }
    match load {
        // LOOKUP, LOOKUP_2C/C1C2, LOOKUP_1C/C0. Match the entire
        // switch field so register-selected IDs cannot enter either set.
        6 | 7 | 9 => {
            let id = (bits >> 23) & 0x1ff;
            let switches = (bits >> 38) & 127;
            match (load, switches, id) {
                (_, 0, 0 | 1 | 0x80 | 0x81 | 0x100) => Ok(true),
                // Gaudi 2 LOOKUP_1C BV16 takes one VRF source and target.
                (9, 1, 0x8a | 0x120) if (bits >> 2) & 255 < 40 && (bits >> 10) & 255 < 40 => {
                    Ok(true)
                }
                _ => Err(Error::Job),
            }
        }
        0 | 3..=5 | 11..=19 | 21..=22 | 24 | 31 => Ok(false),
        _ => Err(Error::Job),
    }
}

pub(super) fn needs_h6(text: &[u8]) -> Result<bool, Error> {
    if text.is_empty() || !text.len().is_multiple_of(32) {
        return Err(Error::Length);
    }
    let mut required = false;
    for pair in text.chunks_exact(32) {
        let lo = u128::from_le_bytes(pair[..16].try_into().unwrap());
        let hi = u128::from_le_bytes(pair[16..].try_into().unwrap());
        if lo & 1 == 0 {
            if lo & 2 != 0 {
                return Err(Error::Job);
            }
            // LOOP is a solo 256-bit format. Its immediates occupy slots.
            if (lo >> 2) & 63 == 0x22 {
                continue;
            }
            if hi & 3 != 0 {
                return Err(Error::Job);
            }
            required |= arithmetic(lo)?;
            required |= memory(hi, (lo >> 96) as u32)?;
        } else {
            for half in [lo, hi] {
                required |= match half & 3 {
                    1 => arithmetic(half)?,
                    3 if (half >> 81) & 0x7fff == 0 => memory(half, (half >> 96) as u32)?,
                    _ => return Err(Error::Job),
                };
            }
        }
    }
    Ok(required)
}

// Only authenticated instruction pairs reach this check. Gen3 SPU
// JMPA (0x25) is position dependent, including its register form.
// A full-width LOOP has no second SPU. In compressed pairs, only
// arithmetic halves carry SPU opcodes. See CORPUS_TRACEABILITY.md.
pub(super) fn has_absolute_jump(text: &[u8]) -> bool {
    text.chunks_exact(32).any(|pair| {
        let jmpa = |byte: u8| byte >> 2 == 0x25;
        if pair[0] & 1 == 0 {
            jmpa(pair[0])
        } else {
            [pair[0], pair[16]]
                .into_iter()
                .any(|b| b & 3 == 1 && jmpa(b))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan(lo: u128, hi: u128) -> Result<bool, Error> {
        needs_h6(&[lo.to_le_bytes(), hi.to_le_bytes()].concat())
    }

    #[test]
    fn both_compressed_positions_and_full_slots() {
        let nop = 0x03e0_0000_007c_0003;
        assert_eq!(scan(nop, nop), Ok(false));
        // Gaudi 2 has seven store switch bits, including bit 80.
        assert_eq!(scan(nop | (1 << 80), nop), Ok(false));
        assert!(scan(nop | (1 << 81), nop).is_err());
        let get = 0x2f << 45;
        assert_eq!(scan(get, 0), Ok(true));
        assert_eq!(scan(nop, get | 1), Ok(true));
        // SDK 2.7.33 compressed LOOKUP_2C BV32 D2, V4, 0x80.
        assert_eq!(scan(nop, 0x80_00000000_03e00000_401c0813), Ok(true));
    }

    #[test]
    fn only_qualified_immediate_bv32_lookups_in_every_position() {
        let nop = 0x03e0_0000_007c_0003;
        for op in [6, 7, 9] {
            let check = |id: u128, switches: u128, expected| {
                let load: u128 = (op << 18) | (id << 23) | (switches << 38);
                for (lo, hi) in [(0, load), (load | 3, nop), (nop, load | 3)] {
                    assert_eq!(
                        scan(lo, hi),
                        expected,
                        "op={op} id={id:#x} switches={switches:#x}"
                    );
                }
            };
            for id in [0, 1, 0x80, 0x81, 0x100] {
                check(id, 0, Ok(true));
                // Includes SW_LUT_PTR (bit 3), even with an otherwise valid ID.
                for switches in 1..=127 {
                    check(id, switches, Err(Error::Job));
                }
            }
            for id in [0x7f, 0x82, 0xff, 0x101] {
                check(id, 0, Err(Error::Job));
            }
        }
    }

    #[test]
    fn bv16_only_accepts_the_two_immediate_1c_forms() {
        let nop = 0x03e0_0000_007c_0003;
        let check = |bits: u128, expected| {
            for (lo, hi) in [(0, bits), (bits | 3, nop), (nop, bits | 3)] {
                assert_eq!(scan(lo, hi), expected, "bits={bits:x}");
            }
        };
        for op in [6u128, 7, 9] {
            for id in 0..=511 {
                let bits = (op << 18) | (id << 23) | (1 << 38);
                let valid = op == 9 && matches!(id, 0x8a | 0x120);
                check(bits, if valid { Ok(true) } else { Err(Error::Job) });
            }
            for id in [0x8au128, 0x120] {
                let bits = (op << 18) | (id << 23);
                for sw in 0..=127 {
                    if sw != 1 {
                        check(bits | (sw << 38), Err(Error::Job));
                    }
                }
            }
        }
        for id in [0x8au128, 0x120] {
            let load = (9 << 18) | (id << 23) | (1 << 38);
            for reg in 0..=255 {
                let expected = if reg < 40 { Ok(true) } else { Err(Error::Job) };
                check(load | (reg << 2), expected);
                check(load | (reg << 10), expected);
            }
            assert_eq!(scan(load | 3, load | 3 | (8 << 38)), Err(Error::Job));
        }
        // Compiler 2.7.33, bf16-silu.c offsets 0x4c0 and 0x5e0.
        assert_eq!(
            scan(
                0x8a_00000003_e0000040_4524100f,
                0x120_00000003_e0000040_90241407
            ),
            Ok(true)
        );
    }

    #[test]
    fn finding_a_dependency_does_not_end_the_scan() {
        let valid = 3u128 | (7 << 18) | (0x100 << 23);
        let register = 3u128 | (9 << 18) | (0x81 << 23) | (8 << 38);
        assert_eq!(scan(valid, register), Err(Error::Job));
        assert_eq!(scan(valid, 0), Err(Error::Job));
        let mut text = valid.to_le_bytes().repeat(2);
        text.extend([0; 16]);
        text.extend(((9u128 << 18) | (0x101 << 23)).to_le_bytes());
        assert_eq!(needs_h6(&text), Err(Error::Job));
    }

    #[test]
    fn malformed_pairs_unknown_opcodes_and_rebasing_fail_closed() {
        assert!(needs_h6(&[3; 16]).is_err());
        assert!(needs_h6(&[255; 32]).is_err());
        for (a, b) in [
            (1, 0),
            (2, 0),
            (0, 1 << 18),
            (33 << 45, 0),
            (0, 30 << 61),
            (0, (7 << 18) | (511 << 23)),
            (1 | (47 << 45), 2),
        ] {
            assert!(scan(a, b).is_err());
        }
        let store = (5 << 61) | (1 << 53) | (127 << 45);
        assert!(scan(0xddcu128 << 96, store).is_err());
        assert!(scan(1, store | 3 | (0xcc0 << 96)).is_err());
    }
}
