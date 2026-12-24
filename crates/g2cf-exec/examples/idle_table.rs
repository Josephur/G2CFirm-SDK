// SPDX-License-Identifier: MIT OR Apache-2.0
//! A TPC-only program between two runs of one Compact program.
//! Offline by default. Live modes require an exclusive lease, the default
//! Reports MME image and its SCAL override.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "idle_table/live.rs"]
mod live;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> live::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args[..] {
        [] | ["offline"] => live::offline(),
        ["preflight"] => live::preflight(),
        ["check"] => live::run(None),
        ["forward", build] => live::run(Some((build, false))),
        ["reverse", build] => live::run(Some((build, true))),
        _ => Err(
            "usage: idle_table [offline | preflight | check | forward LABEL | reverse LABEL]"
                .into(),
        ),
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
