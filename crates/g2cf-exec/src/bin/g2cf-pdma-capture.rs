// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline stock image / queue checks and an explicitly leased stock probe.

use g2cf_exec::pdma::capture::{self, Layout};
use g2cf_proto::pdma::Role;
use std::io::Read;

const USAGE: &str = "usage: g2cf-pdma-capture --images DIRECTORY | --decode {rx|tx} {stock|experimental} PACKET | --preflight | --capture | --capture-d2d | --capture-fill | --q0-preflight | --q0-boot | --q0-single | --q0-sweep | --device-preflight | --device-boot | --device-single | --device-sweep";

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use g2cf_exec::runtime::pdma::queue::Region;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn qualification_regions(bytes: u32, round: u32, sweep: bool) -> Vec<Region> {
    (0..=round % 4)
        .map(|lane| {
            let n = if sweep {
                [128, 3968, 4096, 4224, 65536, 262144, 262272, 393216]
                    [((round + lane) % 8) as usize]
            } else {
                4096
            };
            Region {
                host: 128 + (3 - lane) * (bytes / 4),
                device: 256 + lane * (bytes / 4),
                bytes: n,
            }
        })
        .collect()
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn required_totals(sweep: bool) -> [[u32; 4]; 2] {
    if sweep {
        // One initial upload, two full downloads per round, and 90
        // scattered copies in each direction. 21 cross the 256 KiB limit.
        [[108, 162, 687, 4], [37, 91, 119, 2]]
    } else {
        [[3, 3, 3, 0], [2, 2, 2, 0]]
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn qualify(sweep: bool) -> Result<(), Box<dyn std::error::Error>> {
    use g2cf_exec::runtime::pdma::queue::with_queue;
    let rounds = if sweep { 36 } else { 1 };
    let bytes = if sweep { 2 << 20 } else { 32768 };
    let all = [Region {
        host: 0,
        device: 0,
        bytes,
    }];
    let result = with_queue(bytes, rounds * 3, |q| {
        let mut expected = vec![0xa7; bytes as usize];
        let mut src = vec![0; expected.len()];
        let mut actual = src.clone();
        let mut guarded = src.clone();
        q.upload(&expected, &all)?;
        for round in 0..rounds {
            // Asymmetric host/device offsets and distinct data at every
            // lane and round catch reversed routes, stale or partial copies.
            for (i, w) in src.chunks_exact_mut(4).enumerate() {
                let v = (i as u32)
                    .wrapping_mul(0x635a_17d3)
                    .wrapping_add(0x9543_5781u32.wrapping_mul(round + 1));
                w.copy_from_slice(&v.rotate_left(11).to_le_bytes());
            }
            let batch = qualification_regions(bytes, round, sweep);
            q.upload(&src, &batch)?;
            for r in &batch {
                let (h, d, n) = (r.host as usize, r.device as usize, r.bytes as usize);
                expected[d..d + n].copy_from_slice(&src[h..h + n]);
            }
            for pass in 0..3 {
                if pass == 1 {
                    actual.fill(0x5d);
                    guarded.fill(0x5d);
                    for r in &batch {
                        let (h, d, n) = (r.host as usize, r.device as usize, r.bytes as usize);
                        guarded[h..h + n].copy_from_slice(&expected[d..d + n]);
                    }
                    q.download(&mut actual, &batch)?;
                    if actual != guarded {
                        return Err("PDMA D2H payload or outer guard".into());
                    }
                } else {
                    for (v, &b) in actual.iter_mut().zip(&expected) {
                        *v = !b;
                    }
                    q.download(&mut actual, &all)?;
                    if actual != expected {
                        return Err("PDMA HBM payload or guard changed".into());
                    }
                }
            }
        }
        Ok(q.progress())
    })?;
    if result != required_totals(sweep) {
        return Err(format!("PDMA Q0 terminal counts {result:?}").into());
    }
    println!(
        "PASS GPQ1 stock scheduler rounds={rounds} exact bytes, guards, private receipts, CG, revoke and close. RX/TX [commands, transfers, packets, credits] {result:?}"
    );
    Ok(())
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod device_trial {
    use super::Region;
    use g2cf_exec::{
        pdma::device::{Operation, Region as Lane},
        runtime::pdma::queue::with_device_queue,
    };

    fn geometry(sweep: bool) -> (u32, u32, [[u32; 4]; 2]) {
        if sweep {
            // 108 complete HBM reads, 36 complete uploads and 90 lanes
            // each of copy and fill. 21 lanes cross a 256 KiB boundary.
            (4 << 20, 36, [[180, 288, 1950, 7], [36, 36, 576, 1]])
        } else {
            (256 << 10, 1, [[5, 7, 7, 0], [1, 1, 1, 0]])
        }
    }

    fn lanes(bytes: u32, round: u32, sweep: bool) -> Vec<Lane> {
        let stride = bytes / 8;
        let count = if sweep { 1 + round % 4 } else { 2 };
        (0..count)
            .map(|rank| Lane {
                src: 128 + rank * stride,
                dst: bytes / 2 + 256 + (3 - rank) * stride,
                bytes: if sweep {
                    [128, 3968, 4096, 4224, 65536, 262144, 262272, 393216]
                        [((round + rank) % 8) as usize]
                } else {
                    [16384, 8192][rank as usize]
                },
            })
            .collect()
    }

    // The entire source and every guard vary per round. Every written
    // destination byte has to change for BOTH the copy and the later fill.
    fn seed(data: &mut [u8], round: u32, lanes: &[Lane], fill: u8) {
        for (i, w) in data.chunks_exact_mut(4).enumerate() {
            let v = (i as u32)
                .wrapping_mul(0xb41f_0a3d)
                .wrapping_add(0xa157_b0d3_u32.wrapping_mul(round + 1));
            w.copy_from_slice(&v.rotate_left(9).to_le_bytes());
        }
        for x in lanes {
            for i in 0..x.bytes as usize {
                let src = &mut data[x.src as usize + i];
                if *src == fill {
                    *src ^= 1;
                }
                data[x.dst as usize + i] = !*src;
            }
        }
    }

    pub(super) fn run(sweep: bool) -> Result<(), Box<dyn std::error::Error>> {
        let (bytes, rounds, totals) = geometry(sweep);
        let all = [Region {
            host: 0,
            device: 0,
            bytes,
        }];
        let got = with_device_queue(bytes, rounds * 3, |q| {
            let mut expected = vec![0; bytes as usize];
            let mut observed = expected.clone();
            for round in 0..rounds {
                let mut lanes = lanes(bytes, round, sweep);
                let fill = [0xaa, 0x00, 0xff, 0x55, 0x81, 0x5d][round as usize % 6];
                seed(&mut expected, round, &lanes, fill);
                q.upload(&expected, &all)?;
                for stage in 0..3 {
                    if stage == 1 {
                        q.device(Operation::Copy, &lanes)?;
                        for x in &lanes {
                            expected.copy_within(
                                x.src as usize..(x.src + x.bytes) as usize,
                                x.dst as usize,
                            );
                        }
                    } else if stage == 2 {
                        for x in &mut lanes {
                            x.src = 0;
                        }
                        q.device(Operation::Fill(fill), &lanes)?;
                        for x in &lanes {
                            expected[x.dst as usize..(x.dst + x.bytes) as usize].fill(fill);
                        }
                    }
                    for (dst, &src) in observed.iter_mut().zip(&expected) {
                        *dst = !src;
                    }
                    q.download(&mut observed, &all)?;
                    if observed != expected {
                        return Err(format!(
                            "GPQ2 data, source or guard mismatch, round={round} stage={stage}"
                        )
                        .into());
                    }
                }
            }
            Ok(q.progress())
        })?;
        if got != totals {
            return Err(format!("GPQ2 RX and GPQ1 TX terminal counts {got:?}").into());
        }
        println!(
            "PASS GPQ2 RX and GPQ1 TX with stock scheduler, {rounds} rounds of {bytes} bytes. Exact preimage, strided copy, byte fill, guards, three CG/TDR and private receipts, revoke and close. RX/TX [commands, transfers, packets, credits] {got:?}"
        );
        Ok(())
    }

    #[test]
    fn device_fixture_disjoint_poison_and_independent_counts() {
        for sweep in [false, true] {
            let (bytes, rounds, expected) = geometry(sweep);
            let mut data = vec![0; bytes as usize];
            let mut n = 0;
            let mut chunks = 0;
            for round in 0..rounds {
                let a = lanes(bytes, round, sweep);
                let fill = [0xaa, 0, 0xff, 0x55, 0x81, 0x5d][round as usize % 6];
                seed(&mut data, round, &a, fill);
                for (i, x) in a.iter().enumerate() {
                    assert_eq!((x.src | x.dst | x.bytes) & 127, 0);
                    assert!(x.src > 0 && x.src + x.bytes < bytes / 2);
                    assert!(x.dst > bytes / 2 && x.dst + x.bytes < bytes);
                    for prev in &a[..i] {
                        assert!(prev.src + prev.bytes < x.src && x.dst + x.bytes < prev.dst);
                    }
                    assert!((0..x.bytes as usize).all(|j| {
                        let s = data[x.src as usize + j];
                        s != fill && data[x.dst as usize + j] == !s
                    }));
                    n += 1;
                    chunks += x.bytes.div_ceil(262144);
                }
            }
            let predict = |commands, transfers, packets| {
                [
                    commands,
                    transfers,
                    packets,
                    (12 * commands + 20 * transfers) / 1024,
                ]
            };
            let full = rounds * bytes.div_ceil(262144);
            assert_eq!(
                expected[0],
                predict(5 * rounds, 3 * rounds + 2 * n, 3 * full + 2 * chunks)
            );
            assert_eq!(expected[1], predict(rounds, rounds, full));
        }
    }
}

fn decode(role: &str, shape: &str, path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let role = match role {
        "rx" => Role::Rx,
        "tx" => Role::Tx,
        _ => return Err(USAGE.into()),
    };
    let layout = match shape {
        "stock" => Layout::Stock1242,
        "experimental" => Layout::Experimental,
        _ => return Err(USAGE.into()),
    };
    if !std::fs::metadata(path)?.is_file() {
        return Err("expected a regular offline queue packet".into());
    }
    let mut data = Vec::with_capacity(97);
    std::fs::File::open(path)?.take(97).read_to_end(&mut data)?;
    if !data.len().is_multiple_of(4) {
        return Err("partial queue word or oversized packet".into());
    }
    let words: Vec<_> = data
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let batch = capture::decode(role, 0, layout, &words)?;
    println!(
        "OFFLINE {role:?} Q0 {layout:?} syntax valid, transfers={} words={}. No ownership or completion proof.",
        batch.batch_count(),
        words.len()
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        ["--images", root] => {
            capture::check_stock(root.as_ref())?;
            println!("PASS stock compute scheduler, PDMA RX/TX hashes and 5 queue records");
        }
        ["--decode", role, shape, path] => decode(role, shape, path)?,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        ["--device-preflight"] => {
            g2cf_exec::runtime::pdma::Workers::DeviceQueue.preflight()?;
            println!(
                "PASS GPQ2 RX and GPQ1 TX, pinned scheduler, SCAL configuration and libraries, no accelerator access"
            );
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        ["--device-boot"] => {
            g2cf_exec::runtime::pdma::queue::with_device_queue(4096, 1, |_| Ok(()))?;
            println!(
                "PASS GPQ2 RX and GPQ1 TX, three stream bindings and both revocations without DMA"
            );
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        ["--device-single"] => device_trial::run(false)?,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        ["--device-sweep"] => device_trial::run(true)?,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        ["--q0-preflight"] => {
            g2cf_exec::runtime::pdma::Workers::StockQueue.preflight()?;
            println!(
                "PASS GPQ1 pair, pinned stock scheduler, SCAL configuration and libraries, no accelerator access"
            );
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        ["--q0-boot"] => {
            g2cf_exec::runtime::pdma::queue::with_queue(4096, 1, |_| Ok(()))?;
            println!(
                "PASS GPQ1 pair idle, stock scheduler, both grants acknowledged and revoked without DMA"
            );
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        ["--q0-single"] => qualify(false)?,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        ["--q0-sweep"] => qualify(true)?,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        ["--preflight"] => {
            g2cf_exec::runtime::pdma::capture::preflight()?;
            println!("PASS PDMA stock files, SCAL config and libraries, no accelerator access");
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        ["--capture-d2d"] => g2cf_exec::runtime::pdma::capture::run_device(false)?,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        ["--capture-fill"] => g2cf_exec::runtime::pdma::capture::run_device(true)?,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        ["--capture"] => {
            for observed in g2cf_exec::runtime::pdma::capture::run()? {
                let matched = observed.layout == Layout::Experimental;
                println!("PDMA Q0 {observed:?} experimental_wire_match={matched}");
            }
            println!(
                "PASS attributed observations, exact payloads, guards, CG drain and clean close"
            );
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[test]
fn stock_schedule_is_guarded_and_exact_in_both_directions() {
    for (bytes, rounds, sweep) in [(32768, 1, false), (2 << 20, 36, true)] {
        let packets = (bytes + 0x3ffff) >> 18;
        let mut transfers = 0;
        let mut pieces = 0;
        for i in 0..rounds {
            let regions = qualification_regions(bytes, i, sweep);
            assert_eq!(regions.len(), (i % 4 + 1) as usize);
            for (j, r) in regions.iter().enumerate() {
                for offset in [r.host, r.device] {
                    assert!(offset > 0 && offset + r.bytes < bytes);
                    assert_eq!((offset | r.bytes) % 128, 0);
                }
                for other in &regions[..j] {
                    let apart = |a: u32, b: u32| a + r.bytes < b || b + other.bytes < a;
                    assert!(apart(r.host, other.host));
                    assert!(apart(r.device, other.device));
                }
                transfers += 1;
                pieces += r.bytes.div_ceil(262144);
            }
        }
        let predict = |full| {
            let commands = rounds + full;
            let count = transfers + full;
            [
                commands,
                count,
                pieces + full * packets,
                (12 * commands + 20 * count) / 1024,
            ]
        };
        assert_eq!(required_totals(sweep), [predict(2 * rounds), predict(1)]);
    }
}
