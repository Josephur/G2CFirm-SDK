// SPDX-License-Identifier: MIT OR Apache-2.0
//! Products over rows of B that hold several heads side by side, against
//! the same products of one head over dense rows. Offline by default. Live
//! modes require an exclusive lease. `check` compares every output byte,
//! `graph` writes the rows and reads them strided in one program. The timed
//! modes check completions only.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "shared_rows/live.rs"]
mod live;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "shared_rows/plans.rs"]
mod plans;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> plans::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args[..] {
        [] | ["offline"] => plans::offline(),
        ["check"] => live::run(live::check),
        ["graph"] => live::run(live::graph),
        ["forward"] => live::run(|s| live::timed(s, false)),
        ["reverse"] => live::run(|s| live::timed(s, true)),
        _ => Err("usage: shared_rows [offline | check | graph | forward | reverse]".into()),
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
