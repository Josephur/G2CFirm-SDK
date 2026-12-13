// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in, leased resident synchronization qualification.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use g2cf_exec::runtime::{self, dag};
    let args: Vec<_> = std::env::args().skip(1).collect();
    let reverse = args.last().is_some_and(|s| s == "--reverse");
    let start = std::time::Instant::now();
    match &args[..args.len() - usize::from(reverse)] {
        [mode] if mode == "--stock-preflight" => runtime::preflight()?,
        [mode] if mode == "--compact-preflight" => runtime::dag_report_preflight()?,
        [mode, add] if mode == "--stock" => dag::fast_sync_sweep(add.as_ref(), reverse)?,
        [mode, add, route] if mode == "--tpc" => {
            dag::tpc_fast_sync_sweep(add.as_ref(), route.as_ref(), reverse)?
        }
        [mode, slice, add] if mode == "--compact" => {
            dag::compact_fast_sync_sweep(slice.as_ref(), add.as_ref(), reverse)?
        }
        _ => return Err("expected --stock-preflight | --compact-preflight | --stock ADD.bin [--reverse] | --tpc ADD.bin ROUTE.bin [--reverse] | --compact SLICE.bin ADD.bin [--reverse]".into()),
    }
    println!(
        "PASS {} reverse={reverse} total={:?}",
        args[0],
        start.elapsed()
    );
    Ok(())
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() {
    eprintln!("Direct-SCAL requires Linux x86_64");
    std::process::exit(1);
}
