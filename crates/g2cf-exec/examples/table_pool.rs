// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compact programs whose run tables share pages of the private table pool.
//! Offline by default. Live modes require an exclusive lease, the default
//! MME image and its SCAL override.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "table_pool/check.rs"]
mod check;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "table_pool/live.rs"]
mod live;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> live::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args[..] {
        [] | ["offline"] => live::offline(),
        ["preflight"] => live::preflight(),
        ["check"] => live::with_session(check::run),
        ["places"] => live::with_session(|s| check::places(s, false)),
        ["places", "reverse"] => live::with_session(|s| check::places(s, true)),
        ["time", label] => live::with_session(|s| live::time(s, label)),
        _ => Err(
            "usage: table_pool [offline | preflight | check | places [reverse] | time LABEL]"
                .into(),
        ),
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
