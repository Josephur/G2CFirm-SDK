// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline by default. Live modes require the runtime's exclusive lease.
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() -> Result<()> {
    use g2cf_exec::runtime::{
        compact_sram_b_check, compact_sram_b_offline, dag_sram_b_preflight, fp8_preflight,
        fp8_sweep,
    };
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args[..] {
        [] | ["--offline"] => {
            fp8_preflight(false)?;
            compact_sram_b_offline()
        }
        ["--offline-sram-b"] => compact_sram_b_offline(),
        ["--sram-b"] => compact_sram_b_check(),
        ["--sram-b-preflight"] => {
            compact_sram_b_offline()?;
            dag_sram_b_preflight()
        }
        ["--fp8-smoke"] => fp8_sweep(true),
        ["--fp8-sweep"] => fp8_sweep(false),
        _ => Err("usage: g2cf-matrix [--offline | --fp8-smoke | --fp8-sweep | --offline-sram-b | --sram-b-preflight | --sram-b]".into()),
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() -> Result<()> {
    Err("g2cf-matrix requires Linux x86-64".into())
}
