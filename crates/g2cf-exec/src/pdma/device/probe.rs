// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fixed inputs and expected queue snapshots for the device-stream probe.
use super::*;
use crate::pdma::capture::{TAIL, WORDS};

// One 4 KiB setup copy followed by two singles, then a terminal two-lane
// copy or fill. The DCCM observer reads only the existing 18-word window.
pub(crate) const SIZE: u32 = 64 << 20;
const HALF: u32 = SIZE / 2;
const SETUP: Region = Region {
    src: 4096,
    dst: HALF + 8192,
    bytes: 4096,
};
const LEAD: Region = Region {
    src: 65536,
    dst: HALF + 131072,
    bytes: 30 << 20,
};
const PREVIOUS: Region = Region {
    src: 31 << 20,
    dst: HALF + (31 << 20),
    bytes: 65536,
};

fn terminal(op: Operation) -> [Region; 2] {
    let copy = op == Operation::Copy;
    [
        Region {
            src: if copy { HALF - 65536 } else { 0 },
            dst: SIZE - 524288,
            bytes: 32768,
        },
        Region {
            src: if copy { HALF - 262144 } else { 0 },
            dst: SIZE - 32768,
            bytes: 16384,
        },
    ]
}

pub(crate) fn probe_words(hbm: PdmaWindow, op: Operation) -> Result<(Vec<u32>, Vec<u32>), Error> {
    if hbm.bytes != SIZE || hbm.alignment != 128 {
        return Err(Error::Bounds);
    }
    let first = scheduler(0, hbm, Operation::Copy, &[SETUP])?;
    let mut burst = scheduler(36, hbm, Operation::Copy, &[LEAD])?;
    burst.extend(scheduler(72, hbm, Operation::Copy, &[PREVIOUS])?);
    burst.extend(scheduler(108, hbm, op, &terminal(op))?);
    if first.len() != 9 || burst.len() != 32 {
        return Err(Error::Shape);
    }
    Ok((first, burst))
}

/// Construct disjoint source and destination data. Every destination byte
/// differs from its own expected value before the dispatch.
pub(crate) fn fixture(op: Operation) -> (Vec<u8>, Vec<u8>) {
    let mut before = vec![0; SIZE as usize];
    for (i, w) in before.chunks_exact_mut(4).enumerate() {
        let value = (i as u32)
            .wrapping_mul(0x619c_e3d7)
            .wrapping_add(0x5d79_24b1);
        w.copy_from_slice(&value.rotate_left(7).to_le_bytes());
    }
    let mut after = before.clone();
    for (action, r) in [SETUP, LEAD, PREVIOUS]
        .map(|r| (Operation::Copy, r))
        .into_iter()
        .chain(terminal(op).map(|r| (op, r)))
    {
        let dst = r.dst as usize;
        let src = r.src as usize;
        let n = r.bytes as usize;
        let out = &mut after[dst..dst + n];
        match action {
            Operation::Copy => out.copy_from_slice(&before[src..src + n]),
            Operation::Fill(v) => out.fill(v),
        }
        for (b, &v) in before[dst..dst + n].iter_mut().zip(out.iter()) {
            *b = !v;
        }
    }
    (before, after)
}

/// No sampled word is used as an address, command, count or flag.
pub(crate) fn verify_probe(
    hbm: PdmaWindow,
    op: Operation,
    before: &[u32; WORDS],
    samples: &[[u32; TAIL]; 4],
    after: &[u32; WORDS],
) -> Result<(), Error> {
    if before
        .iter()
        .chain(after)
        .any(|&w| w != p::DCCM_QUEUE_POISON)
    {
        return Err(Error::Dirty);
    }
    let mut expected = [p::DCCM_QUEUE_POISON; TAIL];
    expected[0] = if op == Operation::Copy {
        0x000a_0020
    } else {
        0x002a_0020
    };
    expected[1] = 0x8000_0001;
    // SM3, pdma_device2device_completion_queue0, fourth rotating short SOB.
    expected[2] = 0xfc70_0000 + (FIRST + 3) * 4;
    let x = records(hbm, op, &terminal(op))?;
    for (words, t) in expected[3..13].chunks_exact_mut(5).zip(x) {
        words.copy_from_slice(&t.words());
    }
    if samples
        .windows(2)
        .any(|pair| pair[0] == expected && pair[1] == expected)
    {
        Ok(())
    } else if samples.contains(&expected) {
        Err(Error::Transient)
    } else if samples.iter().flatten().all(|&w| w == p::DCCM_QUEUE_POISON) {
        Err(Error::Invisible)
    } else {
        Err(Error::Unmatched)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window() -> PdmaWindow {
        PdmaWindow {
            base: p::HBM_USER_BASE + 0xffff_f000,
            bytes: SIZE,
            alignment: 128,
        }
    }

    #[test]
    fn device_terminal_needs_two_consecutive_complete_owned_samples() {
        let h = window();
        let idle = [p::DCCM_QUEUE_POISON; WORDS];
        for op in [Operation::Copy, Operation::Fill(0xaa)] {
            let (first, burst) = probe_words(h, op).unwrap();
            assert_eq!(&first[..4], &[0x6c8, 0x40020, 0, 12]);
            assert_eq!(&burst[..4], &first[..4]);
            assert_eq!(&burst[9..13], &first[..4]);
            let payload = if op == Operation::Copy {
                0x80020
            } else {
                0x280020
            };
            assert_eq!(&burst[18..22], &[0x6c8, payload, 0, 12]);
            let mut end = [p::DCCM_QUEUE_POISON; TAIL];
            end[..3].copy_from_slice(&[payload | (1 << 17), 0x80000001, 0xfc7060dc]);
            end[3..13].copy_from_slice(&burst[22..]);
            let mut snapshots = [[p::DCCM_QUEUE_POISON; TAIL]; 4];
            snapshots[1] = end;
            assert_eq!(
                verify_probe(h, op, &idle, &snapshots, &idle),
                Err(Error::Transient)
            );
            snapshots[3] = end;
            assert_eq!(
                verify_probe(h, op, &idle, &snapshots, &idle),
                Err(Error::Transient)
            );
            snapshots[3].fill(p::DCCM_QUEUE_POISON);
            snapshots[2] = end;
            verify_probe(h, op, &idle, &snapshots, &idle).unwrap();
            for bit in 0..TAIL * 32 {
                let mut corrupt = snapshots;
                for entry in &mut corrupt[1..=2] {
                    entry[bit / 32] ^= 1 << (bit % 32);
                }
                assert!(verify_probe(h, op, &idle, &corrupt, &idle).is_err());
            }
            let mut occupied = idle;
            occupied[WORDS - 1] = 0;
            assert_eq!(
                verify_probe(h, op, &idle, &snapshots, &occupied),
                Err(Error::Dirty)
            );
            assert_eq!(
                verify_probe(h, op, &occupied, &snapshots, &idle),
                Err(Error::Dirty)
            );
        }
    }

    #[test]
    fn device_commands_reject_cross_lane_alias_and_poison() {
        let h = window();
        let a = Region {
            src: 0,
            dst: 4096,
            bytes: 4096,
        };
        for b in [
            Region {
                src: 4096,
                dst: 8192,
                ..a
            },
            Region {
                src: 8192,
                dst: 0,
                ..a
            },
            Region {
                src: 8192,
                dst: 4096,
                ..a
            },
            Region {
                src: SIZE - 128,
                dst: 8192,
                ..a
            },
            Region {
                src: 8192,
                dst: SIZE - 128,
                ..a
            },
            Region {
                src: 0,
                dst: 8192,
                bytes: 0,
            },
        ] {
            assert!(scheduler(0, h, Operation::Copy, &[a, b]).is_err());
        }
        assert!(scheduler(0, h, Operation::Fill(0x8f), &[a]).is_err());
        assert!(scheduler(0, h, Operation::Fill(0xaa), &[Region { src: 128, ..a }]).is_err());
        assert!(scheduler(0, h, Operation::Copy, &[Region { dst: 128, ..a }]).is_err());
        for n in 1..=4 {
            let lanes: Vec<_> = (0..n)
                .map(|i| Region {
                    dst: 4096 * (i + 1),
                    ..a
                })
                .collect();
            for pi in (0..256).step_by(4) {
                let copy = scheduler(pi, h, Operation::Copy, &lanes).unwrap();
                let fill = scheduler(pi, h, Operation::Fill(0xaa), &lanes).unwrap();
                let start = copy.len() - 4 - 5 * n as usize;
                assert_eq!(copy[..start], fill[..start]);
                assert_eq!(copy[start..start + 4], [0x6c8, (n << 18) | 32, 0, 12]);
                assert_eq!(
                    fill[start..start + 4],
                    [0x6c8, (n << 18) | 32 | (1 << 21), 0, 12]
                );
                for t in fill[start + 4..].chunks_exact(5) {
                    assert_eq!(t[1..3], [0xaaaa_aaaa; 2]);
                }
            }
        }
    }

    #[test]
    fn passive_d2d_all_destination_bytes_start_different() {
        for op in [Operation::Copy, Operation::Fill(0xaa)] {
            let (before, after) = fixture(op);
            let mut end = 0;
            for r in [SETUP, LEAD, PREVIOUS].into_iter().chain(terminal(op)) {
                let dst = r.dst as usize;
                let len = r.bytes as usize;
                assert!(end < dst);
                assert_eq!(&before[end..dst], &after[end..dst]);
                assert!(
                    before[dst..dst + len]
                        .iter()
                        .zip(&after[dst..dst + len])
                        .all(|(&b, &a)| b == !a)
                );
                end = dst + len;
            }
            assert!(end < before.len());
            assert_eq!(&before[end..], &after[end..]);
        }
    }
}
