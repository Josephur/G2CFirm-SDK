// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dense FP8-143 N×K products with K below 4096 in one mixed list, against
//! one dispatch per tile. The default mode stays offline.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[allow(dead_code)]
#[path = "nk_widths/cases.rs"]
mod cases;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "fp8_nk_lists/live.rs"]
mod live;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> cases::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [] | ["offline"] => live::offline(),
        [
            mode @ ("pilot" | "check" | "forward" | "reverse" | "tall-check" | "tall-forward"
            | "tall-reverse"),
            add,
        ] => live::run(mode, add),
        _ => Err(
            "usage: fp8_nk_lists [offline | [tall-]check ADD | [tall-]forward ADD | [tall-]reverse ADD | pilot ADD]"
                .into(),
        ),
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
