// SPDX-License-Identifier: MIT OR Apache-2.0
//! Card-to-host reads of resident ranges: byte-exact checks between and
//! beside programs, and paired timing. Needs an exclusive lease and the
//! stock image with the full-SRAM SCAL override.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "host_reads/live.rs"]
mod live;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> live::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args[..] {
        [] | ["offline"] => live::offline(),
        ["check", gib] => live::check(gib.parse()?),
        ["time", rounds] => live::time(rounds.parse()?),
        _ => Err("usage: host_reads [offline | check GIB | time ROUNDS]".into()),
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
