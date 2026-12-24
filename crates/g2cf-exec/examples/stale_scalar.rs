// SPDX-License-Identifier: MIT OR Apache-2.0
//! What an instruction reads from a scalar register that the instruction
//! before it wrote. The rule is in the crate README. Offline by default.
//! `scan` reports the refused pairs of raw kernel texts or ELF objects.
//! `check` requires an exclusive lease of a card with stock firmware.
#[path = "stale_scalar/code.rs"]
mod code;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "stale_scalar/live.rs"]
mod live;

fn main() -> code::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args[..] {
        [] | ["offline"] => code::offline(),
        ["scan", ref files @ ..] if !files.is_empty() => code::scan(files),
        ["emit", folder] => code::write(folder.as_ref()),
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        ["check"] => live::run(8),
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        ["check", runs] => live::run(runs.parse()?),
        _ => {
            Err("usage: stale_scalar [offline | scan FILE... | emit FOLDER | check [RUNS]]".into())
        }
    }
}
