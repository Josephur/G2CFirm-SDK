// SPDX-License-Identifier: MIT OR Apache-2.0
//! Routed tiles of one FP32-output N×K product against the stock product.
//! Offline by default. Live modes require an exclusive lease, the MME image
//! with pitched Compact views and its SCAL override.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "compact_tiles/live.rs"]
mod live;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> live::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args[..] {
        [] | ["offline"] => live::offline(),
        ["preflight"] => live::preflight(),
        ["check"] => live::run(None),
        ["forward"] => live::run(Some(false)),
        ["reverse"] => live::run(Some(true)),
        _ => Err("usage: compact_tiles [offline | preflight | check | forward | reverse]".into()),
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
