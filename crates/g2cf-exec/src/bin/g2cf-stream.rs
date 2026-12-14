// SPDX-License-Identifier: MIT OR Apache-2.0
//! Standalone, opt-in credit and two-flight qualification.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "stream/flights.rs"]
mod flights;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use g2cf_exec::runtime::{dag::stream_sweep, dag_report_preflight};
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["--preflight"] => dag_report_preflight(),
        ["--windows", kernel] => stream_sweep(kernel.as_ref(), false),
        ["--windows", kernel, "--reverse"] => stream_sweep(kernel.as_ref(), true),
        ["--flights"] => flights::run(false, 64),
        ["--compact-flights"] => flights::run(true, 64),
        ["--retained-flights"] => flights::retained(64),
        ["--retained-smoke"] => flights::retained(4),
        ["--smoke"] => flights::run(false, 4),
        ["--compact-smoke"] => flights::run(true, 4),
        _ => Err("usage: g2cf-stream --preflight | --windows ROUTE_SLICE.bin [--reverse] | --[compact-|retained-]flights | --[compact-|retained-]smoke".into()),
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() {
    eprintln!("Direct-SCAL requires x86-64 Linux");
    std::process::exit(2);
}
