// SPDX-License-Identifier: MIT OR Apache-2.0
//! Stock tiled windows and Compact programs in turn on one owner, against
//! the same programs on separate owners. Offline by default. Live modes
//! require an exclusive lease and the images and SCAL override of the
//! named owner. Every owner needs a process of its own.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "compact_windows/live.rs"]
mod live;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "compact_windows/work.rs"]
mod work;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> work::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args[..] {
        [] | ["offline"] => work::offline(),
        ["preflight", owner] => live::preflight(live::Owner::parse(owner)?),
        ["save", owner, dir] => live::save(live::Owner::parse(owner)?, dir.as_ref()),
        ["check", owner, dir] => live::check(live::Owner::parse(owner)?, dir.as_ref()),
        ["time", owner] => live::time(live::Owner::parse(owner)?),
        _ => Err("usage: compact_windows [offline | {preflight | time} OWNER | {save | check} OWNER DIR], OWNER one of stock, compact, reports, sram-b".into()),
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
