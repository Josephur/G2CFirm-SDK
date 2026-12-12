// SPDX-License-Identifier: MIT OR Apache-2.0
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use g2cf_exec::runtime;
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [mode, add, control, special, table] if mode == "--special-check" => {
            runtime::special_check(
                add.as_ref(),
                control.as_ref(),
                special.as_ref(),
                table.as_ref(),
            )?
        }
        [mode, table] if mode == "--h6-setup" => runtime::special_test(None, Some(table.as_ref()))?,
        [mode, control] if mode == "--special-control" => {
            runtime::special_test(Some(control.as_ref()), None)?
        }
        [mode, text, table] if mode == "--special" => {
            runtime::special_test(Some(text.as_ref()), Some(table.as_ref()))?
        }
        [mode, text, table] if mode == "--bf16-silu-check" || mode == "--bf16-silu" => {
            runtime::bf16_silu_test(text.as_ref(), table.as_ref(), mode == "--bf16-silu")?
        }
        [mode, text, table] if mode == "--special-vlm" => {
            runtime::special_vlm_test(text.as_ref(), table.as_ref())?
        }
        [mode, add, vlm, table] if mode == "--dag-vlm" => {
            runtime::dag_vlm_test(add.as_ref(), vlm.as_ref(), table.as_ref())?
        }
        [mode] if mode == "--mme-preflight" => runtime::mme_preflight(runtime::MmeLayout::Compact)?,
        [mode] if mode == "--dag-compact-preflight" => runtime::dag_compact_preflight()?,
        [mode] if mode == "--dag-reduction" => runtime::dag::reduction_sweep(None)?,
        [mode, route] if mode == "--dag-reduction" => {
            runtime::dag::reduction_sweep(Some(route.as_ref()))?
        }
        [mode, route] if mode == "--dag-route-slice" => {
            runtime::dag::route_slice_sweep(route.as_ref())?
        }
        [mode, route, special, table] if mode == "--dag-compact-grouped" => {
            runtime::dag::grouped_sweep(route.as_ref(), special.as_ref(), table.as_ref())?
        }
        [mode, route] if mode == "--dag-compact-snapshots" => {
            runtime::dag::snapshot_sweep(route.as_ref())?
        }
        [mode, route] if mode == "--dag-compact-queues" => {
            runtime::dag::queue_sweep(route.as_ref())?
        }
        [mode, route] if mode == "--dag-compact-windows" => {
            runtime::dag::window_sweep(route.as_ref())?
        }
        [mode, route, add] if mode == "--dag-compact-relays" => {
            runtime::dag::relay_sweep(route.as_ref(), add.as_ref())?
        }
        [mode, route] if mode == "--dag-compact" => {
            runtime::dag::compact_sweep(route.as_ref(), None)?
        }
        [mode, route, special, table] if mode == "--dag-compact" => {
            runtime::dag::compact_sweep(route.as_ref(), Some((special.as_ref(), table.as_ref())))?
        }
        [mode] if mode == "--mme-compact" => {
            runtime::mme_check(runtime::MmeLayout::Compact, false)?
        }
        [mode] if mode == "--mme-v2" => runtime::mme_check(runtime::MmeLayout::Original, false)?,
        [mode] if mode == "--mme-trace" => runtime::mme_check(runtime::MmeLayout::Compact, true)?,
        [mode] if mode == "--preflight" => runtime::preflight()?,
        [mode] if mode == "--probe" => runtime::probe()?,
        [mode] if mode == "--signals" => runtime::signals(false)?,
        [mode] if mode == "--fence" => runtime::signals(true)?,
        [mode] if mode == "--copy" => runtime::roundtrip()?,
        [mode] if mode == "--canary" => runtime::gemms(true)?,
        [mode] if mode == "--gemm" => runtime::gemms(false)?,
        [mode] if mode == "--geometry" => runtime::geometry()?,
        [mode] if mode == "--fp32" => runtime::fp32_sweep()?,
        [mode, path] if mode == "--dag" => runtime::dag::sweep(path.as_ref())?,
        [mode, path] if mode == "--dag-large" => runtime::dag::large_sweep(path.as_ref())?,
        [mode, add, special, table] if mode == "--dag-resident" => {
            runtime::dag::resident_sweep(add.as_ref(), special.as_ref(), table.as_ref())?
        }
        [mode, path] if mode == "--dag-slices" => runtime::dag::slices(path.as_ref())?,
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
                "usage: g2cf-direct --dag-compact-snapshots SLICE.bin | --dag-compact-queues SLICE.bin | --dag-compact-relays SLICE.bin ADD.bin | --dag-compact-windows SLICE.bin | --dag-compact-grouped SLICE.bin SPECIAL.bin H6 | --dag-route-slice SLICE.bin | --dag-reduction [ROUTE.bin] | --mme-preflight | --dag-compact-preflight | --dag-compact ROUTE.bin [SPECIAL.bin H6] | --mme-compact | --mme-v2 | --mme-trace | --special-check ADD CONTROL SPECIAL H6 | --h6-setup H6 | --special-control CONTROL | --special SPECIAL H6 | --bf16-silu-check TEXT H6 | --bf16-silu TEXT H6 | --special-vlm VLM_RMSNORM H6 | --dag-vlm ADD VLM_RMSNORM H6 | --preflight | --probe | --signals | --fence | --copy | --canary | --gemm | --geometry | --fp32 | --dag ADD.bin | --dag-large ADD.bin | --dag-resident ADD.bin SPECIAL.bin H6 | --dag-slices PAIR.bin | --chain ADD.bin | --overlap COPY.bin | --tpc-preflight | --tpc-boot | --tpc COPY.bin | --edma-preflight | --edma-boot | --edma | --sched-preflight | --sched-boot | --sched".into(),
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
