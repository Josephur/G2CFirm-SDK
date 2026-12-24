// SPDX-License-Identifier: MIT OR Apache-2.0
//! Refuse one route word on purpose and go on with a new session. `late`
//! gives up on a completion report before it arrives and does the same.
//! Offline by default. The live check requires an exclusive lease, the
//! default Reports MME image and its SCAL override. With `sram-b` as the
//! first argument it uses the image with pitched Compact views instead.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "refused_route/live.rs"]
mod live;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> live::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    let (pitched, rest) = match args[..] {
        ["sram-b", ref rest @ ..] => (true, rest),
        ref rest => (false, rest),
    };
    match *rest {
        [] | ["offline"] => live::offline(),
        ["preflight"] => live::preflight(pitched),
        ["check"] => live::check(pitched, false),
        ["late"] => live::check(pitched, true),
        _ => Err("usage: refused_route [sram-b] [offline | preflight | check | late]".into()),
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
