// SPDX-License-Identifier: MIT OR Apache-2.0
//! Guarded packed BF16 and FP8-143 N×K products with K below 4096 and partial final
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
    let mut args = std::env::args().skip(1).peekable();
    let fp8 = args.next_if(|a| a == "fp8").is_some();
    let mode = args.next().unwrap_or("offline".into());
    if mode == "offline" {
        return cases::offline();
    }
    if ![
        "pilot",
        "tails",
        "listed",
        "wide",
        "sram",
        "sram-a",
        "heights",
        "reductions",
        "forward",
        "reverse",
    ]
    .contains(&mode.as_str())
    {
        return Err(
            "usage: nk_widths [fp8] [offline | pilot | tails | listed | wide | sram | sram-a | heights | reductions | forward | reverse] [BIAS_A BIAS_B]"
                .into(),
        );
    }
    let biases = match (args.next(), args.next()) {
        (Some(a), Some(b)) if fp8 => [a.parse()?, b.parse()?],
        _ => [7; 2],
    };
    live::run(&mode, fp8.then_some(biases))
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
