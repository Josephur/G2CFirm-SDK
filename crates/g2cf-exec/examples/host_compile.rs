// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compile programs with routed products on the host, then compare them with
//! the programs that a Compact owner prepares and runs.
//! Offline by default. `check` requires an exclusive lease, the default MME
//! image and the `mme-sram.json` SCAL override.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "host_compile/live.rs"]
mod live;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> live::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args[..] {
        [] | ["offline"] => live::offline(),
        ["preflight"] => Ok(g2cf_exec::runtime::dag_report_preflight()?),
        ["check"] => live::check(),
        _ => Err("usage: host_compile [offline | preflight | check]".into()),
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
