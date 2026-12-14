// SPDX-License-Identifier: MIT OR Apache-2.0
//! Explicit direct-ring PDMA qualification, no scheduler traffic.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use g2cf_exec::runtime::pdma::{
        Workers, carry_sweep, fp32_add_trial, preflight_fp32_add, repeat_sweep, round_trip,
    };
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let argv = args.iter().map(String::as_str).collect::<Vec<_>>();
    match argv.as_slice() {
        ["--preflight", which] | ["--boot", which] => {
            let workers = match *which {
                "rx" => Workers::Rx,
                "tx" => Workers::Tx,
                "pair" => Workers::Pair,
                _ => return Err("specify rx, tx or pair".into()),
            };
            if args[0] == "--boot" {
                workers.boot()?
            } else {
                workers.preflight()?
            }
            println!("PASS PDMA {which} {}", args[0]);
            Ok(())
        }
        ["--preflight-fp32-add"] => preflight_fp32_add(),
        ["--fp32-add"] => fp32_add_trial(false),
        ["--fp32-add-sweep"] => fp32_add_trial(true),
        ["--single"] => round_trip(false),
        ["--sweep"] => round_trip(true),
        ["--carry-sweep"] => carry_sweep(),
        ["--repeat-sweep"] => repeat_sweep(),
        _ => Err(concat!(
            "usage: g2cf-pdma {--preflight|--boot} {rx|tx|pair} ",
            "or {--single|--sweep|--carry-sweep|--repeat-sweep} ",
            "or {--preflight-fp32-add|--fp32-add|--fp32-add-sweep}"
        )
        .into()),
    }
}
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() {
    eprintln!("PDMA runtime requires x86-64 Linux");
    std::process::exit(2)
}
