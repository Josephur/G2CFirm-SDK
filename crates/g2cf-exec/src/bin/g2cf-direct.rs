// SPDX-License-Identifier: MIT OR Apache-2.0
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use g2cf_exec::runtime;
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [mode] if mode == "--preflight" => runtime::preflight()?,
        [mode] if mode == "--probe" => runtime::probe()?,
        [mode] if mode == "--signals" => runtime::signals(false)?,
        [mode] if mode == "--fence" => runtime::signals(true)?,
        [mode] if mode == "--copy" => runtime::roundtrip()?,
        [mode] if mode == "--canary" => runtime::gemms(true)?,
        [mode] if mode == "--gemm" => runtime::gemms(false)?,
        [mode] if mode == "--geometry" => runtime::geometry()?,
        [mode] if mode == "--fp32" => runtime::fp32_sweep()?,
        [mode, path] if mode == "--chain" => runtime::chain(path.as_ref())?,
        [mode, path] if mode == "--overlap" => runtime::overlap(path.as_ref())?,
        [mode] if mode == "--tpc-preflight" => runtime::tpc_preflight()?,
        [mode] if mode == "--tpc-boot" => runtime::tpc_engine(None)?,
        [mode, path] if mode == "--tpc" => runtime::tpc_engine(Some(path.as_ref()))?,
        [mode] if mode == "--edma-preflight" => runtime::edma_preflight()?,
        [mode] if mode == "--edma-boot" => runtime::edma_engine(true)?,
        [mode] if mode == "--edma" => runtime::edma_engine(false)?,
        [mode] if mode == "--sched-preflight" => runtime::scheduler_preflight()?,
        [mode] if mode == "--sched-boot" => runtime::scheduler(true)?,
        [mode] if mode == "--sched" => runtime::scheduler(false)?,
        _ => {
            return Err(
                "usage: g2cf-direct --preflight | --probe | --signals | --fence | --copy | --canary | --gemm | --geometry | --fp32 | --chain ADD.bin | --overlap COPY.bin | --tpc-preflight | --tpc-boot | --tpc COPY.bin | --edma-preflight | --edma-boot | --edma | --sched-preflight | --sched-boot | --sched".into(),
            );
        }
    }
    println!("PASS {}", args[0]);
    Ok(())
}
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() {
    eprintln!("Direct-SCAL requires Linux x86_64");
    std::process::exit(1);
}
