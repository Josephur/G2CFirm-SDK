// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline ROT checks by default. Live commands require a private, pinned
//! override and an exclusive lease. The preflight choices open no device.
use g2cf_exec::arena::Arena;
use g2cf_exec::rot::{Counters, Path, Plan, Plane, Turn};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use g2cf_exec::runtime::rot::{self, Trial};
use g2cf_proto::rot::{BLOCK, MAX_HEIGHT, MAX_WIDTH};
use std::fs::File;
use std::io::{BufWriter, Read, Write};

#[path = "rot/axes.rs"]
mod axes;
#[path = "rot/capture.rs"]
mod capture;
#[path = "rot/images.rs"]
mod images;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn audit(mut output: Option<&mut dyn Write>) -> Result<()> {
    // Synthetic addresses for the offline ABI fixtures only.
    let pool = Arena::hbm(0x1001_6001_1000_0000, 262144)?.backing();
    let table = Arena::hbm(0x1001_6000_5000_1000, 2048)?.backing();
    let counters = Counters {
        sm_address: 0x1000_007f_fc50_0000,
        first: 512,
        count: 2,
    };
    let mut count = 0;
    let mut pixels = 0u64;
    for mode in [
        Path::Direct,
        Path::Queue {
            table,
            cg_base: 25728,
            cg_count: 128,
        },
    ] {
        let plan = Plan::new(pool, counters, mode, 4096)?;
        plan.check_windows(0x1001_6000_0000_0000, 0x1001_6000_5000_0000)?;
        let mut ordinal = 0;
        for width in (BLOCK..=MAX_WIDTH).step_by(BLOCK as usize) {
            for height in (BLOCK..=MAX_HEIGHT).step_by(BLOCK as usize) {
                let n = width * height;
                let input: Vec<u8> = (0..n)
                    .map(|i| i.wrapping_mul(0x9e37_79b9).rotate_left(9) as u8)
                    .collect();
                for (flip, padded) in [(false, false), (false, true), (true, false), (true, true)] {
                    ordinal += 1;
                    let planes = std::array::from_fn(|rank| Plane {
                        width,
                        height,
                        src: 128,
                        dst: 65536,
                        src_stride: if padded {
                            width.next_multiple_of(128) + 128
                        } else {
                            width
                        },
                        dst_stride: if padded { 128 } else { height },
                        turn: if (rank == 0) ^ flip {
                            Turn::Clockwise
                        } else {
                            Turn::CounterClockwise
                        },
                    });
                    let page = if matches!(mode, Path::Queue { .. }) {
                        Some(plan.table(ordinal, planes)?)
                    } else {
                        None
                    };
                    for (i, p) in planes.into_iter().enumerate() {
                        let rank = i as u32;
                        let packet = plan.packet(rank, ordinal, p)?;
                        let golden = plan.reference(rank, p, &input)?;
                        if plan.model_packet(rank, p, &input, &packet)? != golden {
                            return Err("packet model disagrees with pixel reference".into());
                        }
                        if let Some(out) = output.as_mut() {
                            let binding = plan.binding(rank)?.words();
                            let request = plan.request(rank, ordinal, p)?.words();
                            for &word in binding
                                .iter()
                                .chain(&request)
                                .chain(&packet)
                                .chain(page.iter().flatten())
                            {
                                out.write_all(&word.to_le_bytes())?;
                            }
                        }
                        pixels += u64::from(n);
                        count += 1;
                    }
                }
            }
        }
    }
    if let Some(out) = output {
        out.flush()?;
    }
    println!("ROT offline PASS  {count} plans  {pixels} exact model pixels  no accelerator access");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [op] if op == "image-sweep" => images::model(images::Suite::TwoPass),
        [op] if op == "axes-audit" => {
            axes::audit(None)?;
            images::model(images::Suite::Rotations)?;
            images::model(images::Suite::All)
        }
        [op, file] if op == "axes-vectors" => {
            axes::audit(Some(&mut BufWriter::new(File::create_new(file)?)))
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        [op] if op == "--axes-preflight" => {
            rot::axes_preflight()?;
            println!(
                "ROT axes preflight PASS  worker, stock scheduler and libraries, no device opened"
            );
            Ok(())
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        [op] if op == "--axes-single" || op == "--axes-sweep" => axes::live(op == "--axes-single"),
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        [op] if op == "--axes-images" => images::live(true, images::Suite::All, true),
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        [op] if op == "--axes-rotations" => images::live(true, images::Suite::Rotations, true),
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        [op, flag] if op == "--axes-rotations" && flag == "--two-pass" => {
            images::live(true, images::Suite::TwoPass, true)
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        [op] if op == "--queue-images" => images::live(true, images::Suite::TwoPass, false),
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        [op, flag] if op == "--queue-images" && flag == "--separate-transfers" => {
            images::live(false, images::Suite::TwoPass, false)
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        [op] if op == "--queue-preflight" => {
            rot::queue_preflight()?;
            println!(
                "ROT Queue 0 preflight PASS  pinned scheduler, worker and libraries, no device opened"
            );
            Ok(())
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        [op] if op == "--queue-single" => rot::run_queue(Trial::Single),
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        [op] if op == "--queue-sweep" => rot::run_queue(Trial::Sweep),
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        [op] if op == "--preflight" => {
            rot::preflight()?;
            println!("ROT preflight PASS  pinned files and libraries, no device opened");
            Ok(())
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        [op] if op == "--boot" => rot::run(Trial::Boot),
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        [op] if op == "--single" => rot::run(Trial::Single),
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        [op] if op == "--sweep" => rot::run(Trial::Sweep),
        [op] if op == "audit" => audit(None),
        [op, file] if matches!(op.as_str(), "image" | "queue-image" | "axes-image") => {
            let mut bytes = Vec::new();
            File::open(file)?
                .take(g2cf_exec::rot::IMAGE_BYTES as u64 + 1)
                .read_to_end(&mut bytes)?;
            if op == "axes-image" {
                g2cf_exec::rot::check_axes_image(&bytes)?;
            } else if op == "queue-image" {
                g2cf_exec::rot::check_queue_image(&bytes)?;
            } else {
                g2cf_exec::rot::check_image(&bytes)?;
            }
            println!("ROT offline {op} PASS  exact container, tag and SHA-256");
            Ok(())
        }
        [op, file] if op == "vectors" => audit(Some(&mut BufWriter::new(File::create_new(file)?))),
        [op, dir] if op == "verify" => capture::verify(std::path::Path::new(dir)),
        _ => {
            const OFFLINE: &str = "usage: g2cf-rot audit | image BIN | queue-image BIN | vectors NEW_FILE | verify CAPTURE_DIR | image-sweep | axes-audit | axes-image BIN | axes-vectors NEW_FILE";
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            let usage = format!(
                "{OFFLINE} | --preflight | --boot | --single | --sweep | --queue-preflight | --queue-single | --queue-sweep | --queue-images [--separate-transfers] | --axes-preflight | --axes-single | --axes-sweep | --axes-images | --axes-rotations [--two-pass]"
            );
            #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
            let usage = OFFLINE;
            Err(usage.into())
        }
    }
}
