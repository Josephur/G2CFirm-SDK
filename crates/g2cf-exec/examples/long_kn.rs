// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dense BF16 K×N products with a direct FP32 store and K through 32,768,
//! against a host model of the accumulation. Offline by default. Live modes
//! require an exclusive lease and the reviewed FP32 add kernel.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "long_kn/live.rs"]
mod live;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "long_kn/model.rs"]
mod model;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> live::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args[..] {
        [] | ["offline"] => live::offline(),
        ["check", add] => live::run(add),
        ["time"] => live::time(false),
        ["time-reverse"] => live::time(true),
        _ => Err("usage: long_kn [offline | check fp32-add.bin | time | time-reverse]".into()),
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
