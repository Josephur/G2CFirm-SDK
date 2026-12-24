// SPDX-License-Identifier: MIT OR Apache-2.0
//! Row mappings of dense products with 128 to 512 output columns. The
//! default mode only builds the plans. Live modes compare each mapping
//! with an integer reference and, on arbitrary bit patterns, with the
//! ordinary 64-row plan. The list modes compare shared lists of row tiles
//! with one dispatch per tile.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "narrow_rows/live.rs"]
mod live;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "narrow_rows/plans.rs"]
mod plans;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> plans::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args[..] {
        [] | ["offline"] => plans::offline(),
        ["check"] => live::run(plans::cases(), 0, false),
        ["forward"] => live::run(plans::cases(), 40, false),
        ["reverse"] => live::run(plans::cases(), 40, true),
        ["placements"] => live::run(plans::placements(), 0, false),
        ["biases"] => live::run(plans::biases(), 0, false),
        ["sizes"] => live::run(plans::sizes(), 0, false),
        ["lists"] => live::run_lists(false),
        ["lists-reverse"] => live::run_lists(true),
        _ => Err(
            "usage: narrow_rows [offline | check | placements | sizes | biases | forward | reverse | lists | lists-reverse]"
                .into(),
        ),
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
