// SPDX-License-Identifier: MIT OR Apache-2.0
//! Guarded packed BF16 N×K products with K below 4096 and partial final
//! tiles, against the same product padded with zeros to K >= 4096 and N a
//! multiple of 512. The default mode stays offline.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "nk_widths/cases.rs"]
mod cases;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "nk_widths/live.rs"]
mod live;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> cases::Result<()> {
    let mode = std::env::args().nth(1).unwrap_or("offline".into());
    if mode == "offline" {
        return cases::offline();
    }
    if !["pilot", "tails", "listed", "wide", "forward", "reverse"].contains(&mode.as_str()) {
        return Err(
            "usage: nk_widths [offline | pilot | tails | listed | wide | forward | reverse]".into(),
        );
    }
    live::run(&mode)
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
