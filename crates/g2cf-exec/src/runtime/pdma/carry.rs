// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent full-width readback for fragmented transfers across 4 GiB.
//! Each individual LIN_DMA stops on its own side of the boundary. Only
//! the ARC's fragment-offset addition needs a carry into the high word.

use super::{
    Desc, Device,
    Direction::{Dev2Dev, Dev2Host, Host2Dev},
    Images, Result, Role, Storage, Worker, Workers, job,
};
use crate::arena::{Arena, Span};

const WORD: u64 = 1 << 32;
const HALF: u32 = 32 << 10;
const SIZE: u32 = HALF * 2;
const DISTANCE: u32 = 20 << 10;
const FILL: u8 = 0xa5;
const RESERVE: u64 = 3 * WORD + SIZE as u64;

// Length before wrap, length after wrap, fragment size. Include both
// full final fragments and tails of a single 128-byte line.
const CASES: [(u32, u32, u32); 4] = [
    (4096, 128, 4096),
    (4096, 4096, 4096),
    (8192, 4224, 4096),
    (8192, 8192, 8192),
];

// The middle window straddles the tested boundary. Its two neighbors
// cover exactly the same low words, so a missed or extra carry still
// lands inside this allocation. Expose just one 64 KiB window per ring.
fn windows(backing: Span) -> Result<[Span; 3]> {
    let base = backing.address();
    let first = base
        .checked_add(u64::from(HALF))
        .and_then(|x| x.checked_next_multiple_of(WORD))
        .ok_or("PDMA boundary overflow")?;
    let offset = first - u64::from(HALF) - base;
    let at = |delta| backing.subspan(offset + delta, u64::from(SIZE));
    Ok([at(0)?, at(WORD)?, at(2 * WORD)?])
}

fn probes(host: u64, device: u64, start: u32, len: u32) -> [Desc; 5] {
    let x = device + u64::from(start);
    let y = host + u64::from(start);
    let delta = u64::from(DISTANCE);
    [
        job(Host2Dev, y, x, len, false),
        job(Dev2Host, x, y, len, false),
        job(Dev2Dev, x, x + delta, len, false),
        job(Dev2Dev, x - delta, x, len, false),
        job(Dev2Dev, u64::from_le_bytes([FILL; 8]), x, len, true),
    ]
}

// No case straddles the boundary inside a single LIN_DMA or lets either
// D2D endpoint touch the first or last 4 KiB of the region.
const _: () = {
    let mut i = 0;
    while i < CASES.len() {
        let (before, after, chunk) = CASES[i];
        assert!(chunk >= 4096 && chunk.is_power_of_two());
        assert!(
            before != 0 && after != 0 && before.is_multiple_of(chunk) && after.is_multiple_of(128)
        );
        assert!(before + after <= DISTANCE);
        assert!(before + DISTANCE + 4096 <= HALF && after + DISTANCE + 4096 <= HALF);
        i += 1;
    }
};

struct Window {
    data: Storage,
    expected: Vec<u8>,
}

impl Window {
    fn new(dev: &mut Device, span: Span) -> Result<Self> {
        let data = Storage::new(dev, span.address(), SIZE)?;
        let host = data.bounce.info.device_address;
        if host >> 32 != (host + u64::from(SIZE) - 1) >> 32 {
            return Err("PDMA control host buffer also crosses 4 GiB".into());
        }
        Ok(Self {
            data,
            expected: vec![0; SIZE as usize],
        })
    }

    // Use two independent base addresses even when a single copy would
    // fit. Reusing the tested fragmentation algorithm for verification
    // could hide matching address mistakes in the two directions.
    fn halves(&self, dev: &Device, worker: &mut Worker) -> Result<()> {
        let jobs = [0, HALF].map(|off| {
            let h = self.data.bounce.info.device_address + u64::from(off);
            let d = self.data.hbm + u64::from(off);
            match worker.role {
                Role::Tx => job(Host2Dev, h, d, HALF, false),
                Role::Rx => job(Dev2Host, d, h, HALF, false),
            }
        });
        worker.submit(dev, &self.data, 0, &jobs)?;
        self.data.verify_host(&self.expected)
    }

    fn read_back(&self, dev: &Device, rx: &mut Worker, scratch: &mut [u8]) -> Result<()> {
        invert(scratch, &self.expected);
        self.data.put_host(scratch)?;
        self.halves(dev, rx)
    }
}

fn invert(dst: &mut [u8], src: &[u8]) {
    for (v, b) in dst.iter_mut().zip(src) {
        *v = !b;
    }
}

fn initialize(dst: &mut [u8], case: usize, lane: usize) {
    // Keep the top bit clear in every seed byte. Its complement can
    // never equal a neighbor's seed, even when a carry is dropped.
    let salt = (case as u32 * 3 + lane as u32 + 1) * 0x0101_0101;
    for (i, word) in dst.chunks_exact_mut(4).enumerate() {
        let sample = ((i as u32).wrapping_mul(0x9e37_79b9) ^ salt) & 0x7f7f_7f7f;
        word.copy_from_slice(&sample.to_le_bytes());
    }
}

/// Run the opt-in 4 GiB carry qualification under an exclusive PDMA
/// pair lease. It reserves just over 12 GiB in the global HBM pool.
/// Only three 64 KiB regions are used. No scheduler packets are sent.
pub fn carry_sweep() -> Result<()> {
    Device::scoped(Images::Pdma(Workers::Pair), exercise)
}

fn exercise(dev: &mut Device) -> Result<()> {
    let mut tx = Worker::discover(dev, Role::Tx)?;
    let mut rx = Worker::discover(dev, Role::Rx)?;
    let allocation = dev.allocate(c"global_hbm", RESERVE, 4096)?;
    let backing = Arena::hbm(allocation.info.device_address, allocation.bytes)?.backing();
    for name in [c"hbm_binary", c"hbm_shared"] {
        let (_, info) = dev.pool_info(name)?;
        let protected = Arena::hbm(info.device_base_address, info.total_size)?.backing();
        if backing.overlaps(protected) {
            return Err("PDMA control range intersects an image or shared pool".into());
        }
    }
    let [below, middle, above] = windows(backing)?;
    let mut lanes = [
        Window::new(dev, below)?,
        Window::new(dev, middle)?,
        Window::new(dev, above)?,
    ];
    // Device::allocate has already proved the one-to-one translation
    // into the same host pool, and that none of these spans wrap.
    let pages = |lane: &Window| {
        [&lane.data.page, &lane.data.bounce]
            .map(|a| (a.info.device_address, a.info.device_address + a.bytes))
    };
    let mut host = lanes.each_ref().map(pages);
    let host = host.as_flattened_mut();
    host.sort_unstable();
    if host.windows(2).any(|pair| pair[0].1 > pair[1].0) {
        return Err("overlap between PDMA control or host data pages".into());
    }
    let mut scratch = vec![0; SIZE as usize];
    let h = lanes[1].data.bounce.info.device_address;
    let d = middle.address();
    let check = |lanes: &[Window; 3], rx: &mut Worker, scratch: &mut [u8]| -> Result<()> {
        for lane in lanes {
            lane.read_back(dev, rx, scratch)?;
        }
        Ok(())
    };
    for (index, (before, after, chunk)) in CASES.into_iter().enumerate() {
        let start = HALF - before;
        let len = before + after;
        let range = start as usize..(start + len) as usize;
        let left = (start - DISTANCE) as usize;
        let right = (start + DISTANCE) as usize;
        let [upload, download, send, receive, fill] = probes(h, d, start, len);
        // Set a distinct full-region pattern in each address space.
        for (i, lane) in lanes.iter_mut().enumerate() {
            initialize(&mut lane.expected, index, i);
            lane.data.put_host(&lane.expected)?;
            lane.halves(dev, &mut tx)?;
        }
        check(&lanes, &mut rx, &mut scratch)?;

        // H2D across the boundary. All destination bytes must change.
        let lane = &mut lanes[1];
        invert(&mut scratch, &lane.expected);
        lane.data.put_host(&scratch)?;
        tx.submit(dev, &lane.data, chunk, &[upload])?;
        lane.data.verify_host(&scratch)?;
        lane.expected[range.clone()].copy_from_slice(&scratch[range.clone()]);
        check(&lanes, &mut rx, &mut scratch)?;

        // D2H to a poisoned subrange, preserving all host and HBM guards.
        let lane = &lanes[1];
        invert(&mut scratch, &lane.expected);
        lane.data.put_host(&scratch)?;
        rx.submit(dev, &lane.data, chunk, &[download])?;
        scratch[range.clone()].copy_from_slice(&lane.expected[range.clone()]);
        lane.data.verify_host(&scratch)?;
        check(&lanes, &mut rx, &mut scratch)?;

        // Move the crossing through each address port independently.
        for (cmd, src, dst) in [(send, range.start, right), (receive, left, range.start)] {
            let lane = &mut lanes[1];
            rx.submit(dev, &lane.data, chunk, &[cmd])?;
            lane.data.verify_host(&lane.expected)?;
            lane.expected.copy_within(src..src + len as usize, dst);
            check(&lanes, &mut rx, &mut scratch)?;
        }
        let lane = &mut lanes[1];
        rx.submit(dev, &lane.data, chunk, &[fill])?;
        lane.data.verify_host(&lane.expected)?;
        lane.expected[range].fill(FILL);
        check(&lanes, &mut rx, &mut scratch)?;
        println!(
            "PASS PDMA carry before={before} after={after} chunk={chunk} H2D D2H D2D-src D2D-dst fill + both neighbors"
        );
    }
    // Per case, six TX controls and one transfer. RX performs six
    // two-half checks of each of three windows plus four transfers.
    let cases = CASES.len() as u32;
    let fragments: u32 = CASES
        .iter()
        .map(|&(lo, hi, c)| lo / c + hi.div_ceil(c))
        .sum();
    if (tx.last.completed_ops, tx.last.issued_chunks) != (7 * cases, 6 * cases + fragments)
        || (rx.last.completed_ops, rx.last.issued_chunks)
            != (40 * cases, 36 * cases + 4 * fragments)
    {
        return Err("unexpected PDMA carry operation or fragment counts".into());
    }
    println!(
        "PDMA carry TX ops={} chunks={} RX ops={} chunks={}",
        tx.last.completed_ops, tx.last.issued_chunks, rx.last.completed_ops, rx.last.issued_chunks
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{build, p};
    use super::*;

    #[test]
    fn owner_covers_both_alias_windows_even_at_a_page_rounding_extreme() {
        for low in [0, 4096, 0x5a00_0000, WORD - u64::from(HALF), WORD - 4096] {
            let base = p::HBM_USER_BASE + WORD + low;
            let backing = Arena::hbm(base, RESERVE).unwrap().backing();
            let all = windows(backing).unwrap();
            assert!(Span::disjoint(&all));
            for s in all {
                assert!(backing.contains(s));
                assert_eq!(s.bytes(), u64::from(SIZE));
                assert_eq!(s.address() as u32, u32::MAX - HALF + 1);
            }
            let max = all[2].address() + all[2].bytes() - base;
            assert!(windows(backing.subspan(0, max - 1).unwrap()).is_err());
            let middle = all[1].address();
            for loc in [0, HALF - 1, HALF, SIZE - 1] {
                let correct = middle + u64::from(loc);
                assert_eq!(correct - WORD, all[0].address() + u64::from(loc));
                assert_eq!(correct + WORD, all[2].address() + u64::from(loc));
            }
        }
    }

    #[test]
    fn every_transfer_needs_a_high_word_change_between_fragments() {
        let host = p::HOST_VA_BASE + WORD;
        let d = p::HBM_USER_BASE + 2 * WORD - u64::from(HALF);
        let mut totals = [0u32; 2];
        for (before, after, chunk) in CASES {
            let jobs = probes(host, d, HALF - before, before + after);
            for (i, cmd) in jobs.into_iter().enumerate() {
                let role = if i == 0 { Role::Tx } else { Role::Rx };
                let plan = build(role, 1, host, d, SIZE, chunk, &[cmd]).unwrap();
                assert_eq!(plan.entry[0], cmd);
                assert_eq!(plan.count, 1);
                assert_eq!(plan.repeat, 1);
                let is_fill = i == 4;
                assert_eq!(cmd.is_memset(), is_fill);
                if is_fill {
                    assert_eq!(cmd.src, u64::from_le_bytes([FILL; 8]));
                }
                let n = plan.chunks_per_repeat().unwrap();
                totals[usize::from(i != 0)] += n;
                let (active, other) = if matches!(i, 1 | 2) {
                    (cmd.src, cmd.dst)
                } else {
                    (cmd.dst, cmd.src)
                };
                assert_eq!(active + u64::from(before), p::HBM_USER_BASE + 2 * WORD);
                assert_eq!(other >> 32, (other + u64::from(cmd.bytes - 1)) >> 32);
                let mut observed = 0;
                for f in 0..n {
                    let first = active + u64::from(f * chunk);
                    let bytes = chunk.min(cmd.bytes - f * chunk);
                    assert_eq!(first >> 32, (first + u64::from(bytes - 1)) >> 32);
                    assert_eq!(first >> 32, (active >> 32) + u64::from(f * chunk >= before));
                    observed += bytes;
                }
                assert_eq!(observed, before + after);
            }
        }
        assert_eq!(totals, [10, 40]);
    }

    #[test]
    fn missed_carry_is_observable_in_the_data_or_the_alias_guard() {
        for (i, (before, after, _)) in CASES.into_iter().enumerate() {
            let mut frames = vec![vec![0u8; SIZE as usize]; 3];
            for (j, frame) in frames.iter_mut().enumerate() {
                initialize(frame, i, j);
            }
            let end = (HALF + after) as usize;
            let start = (HALF - before) as usize;
            let mut upload = vec![0; SIZE as usize];
            invert(&mut upload, &frames[1]);
            let alt = DISTANCE as usize;
            for k in start..end {
                // Both halves, every byte. Invert on upload, copy
                // right, replace from the left, then fill.
                for (j, frame) in frames.iter().enumerate() {
                    assert_ne!(frame[k], upload[k]);
                    if j != 1 {
                        assert_ne!(frame[k], frames[1][k]);
                    }
                }
                assert_ne!(frames[1][k + alt], upload[k]);
                assert_ne!(frames[1][k - alt], upload[k]);
                assert_ne!(frames[1][k - alt], FILL);
            }
        }
    }
}
