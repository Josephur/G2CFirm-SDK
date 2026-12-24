// SPDX-License-Identifier: MIT OR Apache-2.0
//! Shared lists of FP32-output tiles against one dispatch per tile, for row
//! blocks, split rows and column tiles. Offline by default. Live modes
//! require an exclusive lease and the reviewed FP32 add kernel.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "fp32_tiles/live.rs"]
mod live;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> live::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args[..] {
        [] | ["offline"] => live::offline(),
        ["check", add] => live::run(add, 0, false),
        ["forward", add] => live::run(add, 20, false),
        ["reverse", add] => live::run(add, 20, true),
        ["routed", add] => live::routed(add, 20, false),
        ["routed-reverse", add] => live::routed(add, 20, true),
        _ => Err("usage: fp32_tiles [offline | {check | forward | reverse | routed | routed-reverse} fp32-add.bin]".into()),
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
