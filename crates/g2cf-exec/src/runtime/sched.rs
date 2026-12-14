// SPDX-License-Identifier: MIT OR Apache-2.0
//! A dedicated SCAL session for the ARCFARM_0 loop. The scheduler owns
//! compute1 exclusively, with no PDMA or stock scheduler submissions.
use super::{control::Mapping, *};
use g2cf_proto::sched::*;
use std::sync::atomic::{Ordering, fence};
use std::time::{Duration, Instant};

macro_rules! off {
    ($f:ident) => {
        CTRL_OFFSET + std::mem::offset_of!(Ctrl, $f) as u32
    };
}
const _: () = {
    assert!(off!(seq) == 0x3020 && off!(flag_page) == 0x3028 && off!(size) == 0x3030);
    assert!(CCB == CCB_BYTES as u64);
};

pub(super) fn snapshot(map: &Mapping) -> Ctrl {
    read_control::<true>(map)
}

// Stage and comparison commands have no timing or iteration results.
// Read the same identity, binding, generation, state and trap fields
// on every page without fetching unrelated statistics over PCIe.
pub(super) fn receipt(map: &Mapping) -> Ctrl {
    read_control::<false>(map)
}

fn read_control<const FULL: bool>(map: &Mapping) -> Ctrl {
    let mut c = Ctrl::default();
    macro_rules! read {
        ($($f:ident),+) => { $(c.$f = map.read(off!($f));)+ }
    }
    read!(magic, abi, caps, state, fault, arc, clock_build);
    if FULL {
        read!(heartbeat);
    }
    read!(seq, ack, flag_page, host_base, size, reserved);
    if FULL {
        read!(count, reason);
    }
    read!(ecr, eret, efa, erstatus);
    if FULL {
        read!(
            last_token, flag, polls, gaps, gap_min, gap_max, gap_sum, span, now
        );
    }
    read!(bound_base, bound_size, config_bytes);
    c
}

fn ready(c: &Ctrl, base: u32) -> bool {
    ready_with_caps(c, base, CAPS)
}
pub(super) fn ready_with_caps(c: &Ctrl, base: u32, caps: u32) -> bool {
    (c.magic, c.abi, c.caps, c.state, c.fault, c.arc) == (MAGIC, ABI, caps, 2, 0, 0)
        && c.config_bytes == 0x50c
        && c.clock_build & 0x100 != 0
        && c.bound_base == base
        && c.bound_size == CCB_BYTES
        && c.reserved == 0
}

// Estimate TIMER0 ticks per microsecond against a monotonic host clock.
// Both endpoint reads have the same direction and register latency.
pub(super) fn calibrate(map: &Mapping) -> Result<f64> {
    let mut mhz = [0.0; 5];
    for sample in &mut mhz {
        let a = map.read(off!(now));
        let t0 = Instant::now();
        std::thread::sleep(Duration::from_millis(10));
        let b = map.read(off!(now));
        let elapsed = t0.elapsed().as_secs_f64();
        *sample = f64::from(b.wrapping_sub(a)) / (elapsed * 1e6);
    }
    mhz.sort_by(f64::total_cmp);
    println!("scheduler TIMER0 samples MHz {mhz:.3?}");
    if mhz[0] <= 0.0 || mhz[4] > mhz[0] * 1.01 {
        return Err("scheduler clock stopped or unstable".into());
    }
    Ok(mhz[2])
}

const BASE: Command = Command {
    limit: 32,
    head: 57,
    seed: 101,
    delta: 17,
    eos: 0,
    stop_after: 16,
    initial_stop: false,
};
pub(super) fn cases() -> [Command; 6] {
    [
        Command {
            initial_stop: true,
            ..BASE
        },
        Command {
            limit: 1,
            stop_after: 0,
            ..BASE
        },
        BASE,
        Command {
            eos: 101 + 17 * 7,
            stop_after: 0,
            ..BASE
        },
        Command {
            limit: 64,
            stop_after: 0,
            seed: u32::MAX - 1,
            delta: 3,
            ..BASE
        },
        Command {
            head: 0,
            seed: 201,
            ..BASE
        },
    ]
}

pub(super) fn timing_valid(c: &Ctrl) -> bool {
    let gaps = c.count.saturating_sub(1);
    if c.gaps != gaps || c.count > SLOTS {
        return false;
    }
    if gaps == 0 {
        return c.gap_min | c.gap_max | c.gap_sum == 0;
    }
    c.gap_min > 0
        && c.span > c.gap_sum
        && u64::from(c.gap_min) * u64::from(gaps) <= u64::from(c.gap_sum)
        && u64::from(c.gap_sum) <= u64::from(c.gap_max) * u64::from(gaps)
}

pub(super) fn run(dev: &mut Device, boot_only: bool) -> Result<()> {
    let map = Mapping::scheduler(dev)?;
    let compute = Port::bind(dev, c"compute1", c"compute_completion_queue1", 1)?;
    let flag = dev.allocate(c"hbm_shared", 4096, 4096)?;
    let base = compute.ring.info.core_address;
    let page = flag.info.core_address;
    let buf = compute.ring.info.host_address.cast::<u32>();
    let c = snapshot(&map);
    // Match the ARC's own stream binding,
    // both owned allocations and a quiescent generation before publishing.
    if !ready(&c, base)
        || !valid_buffers(base, u32::try_from(compute.ring.bytes)?, page)
        || c.seq | c.ack | c.count | c.ecr != 0
        || !buf.is_aligned()
        || c.heartbeat == map.read(off!(heartbeat))
    {
        return Err(
            format!("invalid scheduler binding host={base:#x} flag={page:#x} {c:#x?}").into(),
        );
    }
    let mhz = calibrate(&map)?;
    println!(
        "PASS ARCFARM_0 magic={MAGIC:#x} ABI={ABI} caps={CAPS:#x} TIMER_BUILD={:#x} clock={mhz:.3} MHz DCCM=65536 CCB={base:#x} HBM={page:#x}",
        c.clock_build
    );
    if boot_only {
        return Ok(());
    }
    map.write(off!(flag_page), page);
    map.write(off!(host_base), base);
    map.write(off!(size), CCB_BYTES);
    for (index, cmd) in cases().into_iter().enumerate() {
        let seq = index as u32 + 1;
        let poison = 0x55aa_0000 | seq;
        let mut expected = vec![poison; CCB_BYTES as usize / 4];
        expected[..COMMAND_WORDS].copy_from_slice(&cmd.encode(seq).map_err(|e| e.to_string())?);
        // SAFETY: The entire aligned live allocation is bound exclusively
        // to this stream. The previous generation has acknowledged.
        unsafe {
            ptr::copy_nonoverlapping(expected.as_ptr(), buf, expected.len());
        }
        let mut ring = [poison; SLOTS as usize];
        let (count, reason, token) = cmd.expected(&mut ring).map_err(|e| e.to_string())?;
        let off = RING_OFFSET as usize / 4;
        expected[off..off + ring.len()].copy_from_slice(&ring);
        let start = Instant::now();
        map.write(off!(seq), seq);
        let mut late = false;
        while map.read(off!(ack)) != seq {
            if map.read(off!(fault)) != 0 {
                return Err(
                    format!("scheduler rejected generation {seq} {:#x?}", snapshot(&map)).into(),
                );
            }
            if !late && start.elapsed() > Duration::from_secs(2) {
                eprintln!(
                    "scheduler pending, retaining mappings {:#x?}",
                    snapshot(&map)
                );
                let _ = std::process::Command::new("hl-smi").status();
                late = true;
            }
            if late {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
        let elapsed = start.elapsed();
        fence(Ordering::SeqCst);
        let c = snapshot(&map);
        if late
            || !ready(&c, base)
            || (c.host_base, c.size, c.flag_page) != (base, CCB_BYTES, page)
            || (c.seq, c.ack, c.polls, c.flag) != (seq, seq, count + 1, u32::from(reason == STOP))
            || (c.count, c.reason, c.last_token) != (count, reason, token)
            || !timing_valid(&c)
        {
            return Err(format!("scheduler completion {seq} mismatch {c:#x?}").into());
        }
        for (i, v) in expected.iter().enumerate() {
            // SAFETY: ACK follows same-window readback. All CCB words
            // including inactive slots and guards remain live until close.
            let got = unsafe { buf.add(i).read_volatile() };
            if got != *v {
                return Err(format!("scheduler CCB word {i} got {got:#x} expected {v:#x}").into());
            }
        }
        let gap = f64::from(c.gap_sum) / f64::from(c.gaps.max(1)) / mhz;
        println!(
            "PASS loop={seq} tokens={count} reason={reason} flag={} polls={} last={token} checked={} B host={:.3} us span_ticks={} gaps={} min={} max={} sum={} mean_gap={gap:.6} us",
            c.flag,
            c.polls,
            CCB_BYTES,
            elapsed.as_secs_f64() * 1e6,
            c.span,
            c.gaps,
            c.gap_min,
            c.gap_max,
            c.gap_sum
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn verify_clock_accounting() {
        let c = Ctrl {
            count: 16,
            gaps: 15,
            gap_min: 11,
            gap_max: 14,
            gap_sum: 180,
            span: 239,
            ..Ctrl::default()
        };
        assert!(timing_valid(&c));
        for bad in [
            Ctrl { count: 0, ..c },
            Ctrl { gaps: 0, ..c },
            Ctrl { gap_sum: 2100, ..c },
            Ctrl { gap_min: 13, ..c },
            Ctrl { span: 100, ..c },
            Ctrl { gap_max: 11, ..c },
        ] {
            assert!(!timing_valid(&bad));
        }
        let mut ring = [0; 64];
        assert_eq!(
            cases().map(|c| c.expected(&mut ring).unwrap().0),
            [0, 1, 16, 7, 64, 16]
        );
    }
}
