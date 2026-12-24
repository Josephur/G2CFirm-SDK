// SPDX-License-Identifier: MIT OR Apache-2.0
//! Row blocks and row loops of FP8-143 N×K products against the 64-row
//! tiles. Offline by default. Live modes require an exclusive lease. They
//! compare every output byte on operands whose sums depend on the order of
//! the accumulation, and on exact operands with a host reference.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "fp8_rows/chunks.rs"]
mod chunks;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "fp8_rows/live.rs"]
mod live;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "fp8_rows/plans.rs"]
mod plans;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> plans::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args[..] {
        [] | ["offline"] => plans::offline(),
        ["pilot"] => live::run(live::Series::Pilot, [7; 2], 0, false),
        ["check"] => live::run(live::Series::Check, [7; 2], 0, false),
        ["check", a, b] => live::run(live::Series::Check, [a.parse()?, b.parse()?], 0, false),
        ["lists"] => live::run_lists(),
        ["forward"] => live::run(live::Series::Timed, [7; 2], 20, false),
        ["reverse"] => live::run(live::Series::Timed, [7; 2], 20, true),
        [order @ ("forward" | "reverse"), a, b] => live::run(
            live::Series::Timed,
            [a.parse()?, b.parse()?],
            20,
            order == "reverse",
        ),
        ["chunks", add] => chunks::run(add, 20, false),
        ["chunks-reverse", add] => chunks::run(add, 20, true),
        _ => Err("usage: fp8_rows [offline | pilot | check [BIAS_A BIAS_B] | lists | {forward | reverse} [BIAS_A BIAS_B] | {chunks | chunks-reverse} fp32-add.bin]".into()),
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
