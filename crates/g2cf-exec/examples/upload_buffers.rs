// SPDX-License-Identifier: MIT OR Apache-2.0
//! Uploads from pinned buffers that worker threads fill: byte-exact checks
//! beside reads and programs, and paired timing against `upload_range`.
//! Needs an exclusive lease and the stock image with the full-SRAM SCAL
//! override.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "upload_buffers/live.rs"]
mod live;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> live::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args[..] {
        [] | ["offline"] => live::offline(),
        ["check", gib] => live::check(gib.parse()?),
        ["time", rounds, gib, threads] => {
            live::time(rounds.parse()?, gib.parse()?, threads.parse()?)
        }
        _ => Err("usage: upload_buffers [offline | check GIB | time ROUNDS GIB THREADS]".into()),
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
