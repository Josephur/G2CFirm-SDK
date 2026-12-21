// SPDX-License-Identifier: MIT OR Apache-2.0
//! Explicit HL-225 worker queue capture comparison. No device is opened
//! for preflight or argument validation.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "queue/coresight.rs"]
mod coresight;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "queue/entry.rs"]
mod entry;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use g2cf_exec::runtime::dag::{queue_replay_sweep, queue_trace_preflight};
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [flag] if flag == "--coresight" => coresight::run(None)?,
        [flag, path] if flag == "--coresight" => coresight::run(Some(path))?,
        [flag, path, mode] if flag == "--entry" => entry::run(path, mode)?,
        [mode] if mode == "--preflight" => queue_trace_preflight()?,
        [path] if !path.starts_with('-') => queue_replay_sweep(path.as_ref(), false)?,
        [path, flag] if !path.starts_with('-') && flag == "--reverse" => {
            queue_replay_sweep(path.as_ref(), true)?
        }
        _ => return Err("usage: g2cf-queue-trace --preflight | --coresight [ADD.bin] | SLICE.bin [--reverse] | --entry ADD.bin (--verify-offline|--single|--forward|--reverse|--independent|--independent-reverse)".into()),
    }
    println!("PASS g2cf-queue-trace");
    Ok(())
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() {
    eprintln!("g2cf-queue-trace requires Linux x86-64");
    std::process::exit(1);
}
