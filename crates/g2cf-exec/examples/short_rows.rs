// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exact, guarded trials of short-M, full-K products with an FP32 store.
//! Offline by default. Live modes require an exclusive lease.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "short_rows/live.rs"]
mod live;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> live::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args[..] {
        [] | ["offline"] => live::offline(),
        ["pilot"] => live::run(2, false),
        ["forward"] => live::run(32, false),
        ["reverse"] => live::run(32, true),
        _ => Err("usage: short_rows [offline | pilot | forward | reverse]".into()),
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
