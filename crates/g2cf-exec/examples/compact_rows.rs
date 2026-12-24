// SPDX-License-Identifier: MIT OR Apache-2.0
//! Routed slots of up to 128 rows against the same rows in 64-row slots, and
//! lists that end early. Offline by default. Live modes require an exclusive
//! lease, the Reports MME image and its SCAL override. With `sram-b` as the
//! first argument they use the image with pitched Compact views instead.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "compact_rows/live.rs"]
mod live;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> live::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    let (pitched, args) = match args[..] {
        ["sram-b", ref rest @ ..] => (true, rest),
        ref rest => (false, rest),
    };
    match *args {
        [] | ["offline"] => live::offline(),
        ["preflight"] => live::preflight(pitched),
        ["rows"] => live::run(pitched, live::Mode::Rows),
        ["tails"] => live::run(pitched, live::Mode::Tails),
        ["forward", label] => live::run(pitched, live::Mode::Time(label, false)),
        ["reverse", label] => live::run(pitched, live::Mode::Time(label, true)),
        ["steps", label] => live::run(pitched, live::Mode::Steps(label, false)),
        ["steps-reverse", label] => live::run(pitched, live::Mode::Steps(label, true)),
        _ => Err("usage: compact_rows [sram-b] [offline | preflight | rows | tails | forward LABEL | reverse LABEL | steps LABEL | steps-reverse LABEL]".into()),
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
