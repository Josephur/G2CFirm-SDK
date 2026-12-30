// SPDX-License-Identifier: MIT OR Apache-2.0
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use g2cf_exec::runtime;
    use std::path::Path;
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [mode] if mode == "--compiler-check" => runtime::native_compiler::check()?,
        [mode] if mode == "--compiler-live" => runtime::native_compiler::live()?,
        [mode] if mode == "--native-check" => runtime::native_check()?,
        [mode] if mode == "--native-tpc" => runtime::native_tpc(false)?,
        [mode, opt] if mode == "--native-tpc" && opt == "--single" => runtime::native_tpc(true)?,
        [mode, rest @ ..] if mode == "--native-bench" => {
            let reverse = rest.last().is_some_and(|s| s == "--reverse");
            let files = match &rest[..rest.len() - usize::from(reverse)] {
                [] => None,
                [add, fused] => Some((Path::new(add), Path::new(fused))),
                _ => return Err("expected --native-bench [ADD.bin ADD-MUL.bin] [--reverse]".into()),
            };
            runtime::native_bench(files, reverse)?
        }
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
        [mode, slab, vlm, table] if mode == "--dag-vlm-window" => {
            runtime::dag_vlm_window_test(slab.as_ref(), vlm.as_ref(), table.as_ref())?
        }
        [mode, add, vlm, table] if mode == "--dag-vlm-trains" => {
            runtime::dag_vlm_train_test(add.as_ref(), vlm.as_ref(), table.as_ref())?
        }
        [mode, add, vlm, table] if mode == "--dag-vlm" => {
            runtime::dag_vlm_test(add.as_ref(), vlm.as_ref(), table.as_ref())?
        }
        [mode] if mode == "--mme-preflight" => runtime::mme_preflight(runtime::MmeLayout::Compact)?,
        [mode] if mode == "--mme-v1-check" => runtime::mme_v1_offline()?,
        [mode] if mode == "--mme-v1-preflight" => runtime::mme_v1_preflight()?,
        [mode] if mode == "--mme-v1" => runtime::mme_v1_check()?,
        [mode] if mode == "--dag-compact-preflight" => runtime::dag_compact_preflight()?,
        [mode] if mode == "--dag-compact-report-preflight" => runtime::dag_report_preflight()?,
        [mode] if mode == "--dag-compact-report-probe" => runtime::dag::report_probe(false)?,
        [mode] if mode == "--dag-compact-report-check" => runtime::dag::report_probe(true)?,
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
        [mode, route, special, table] if mode == "--dag-compact-report-mixed" => {
            runtime::dag::compact_report_mixed(route.as_ref(), special.as_ref(), table.as_ref())?
        }
        [mode, route, tail @ ..]
            if matches!(
                mode.as_str(),
                "--dag-compact-short-programs" | "--dag-compact-pipeline-short"
            ) && (tail.is_empty() || tail == ["--reverse"] || tail == ["--smoke"]) =>
        {
            runtime::dag::compact_short_sweep(
                route.as_ref(),
                tail == ["--reverse"],
                tail == ["--smoke"],
                mode == "--dag-compact-pipeline-short",
            )?
        }
        [mode, route, tail @ ..]
            if matches!(
                mode.as_str(),
                "--dag-compact-sync"
                    | "--dag-compact-pipeline"
                    | "--dag-compact-routed-pipeline"
                    | "--dag-compact-mixed-pipeline"
                    | "--dag-compact-reused-contexts"
            ) && (tail.is_empty() || tail == ["--reverse"] || tail == ["--smoke"]) =>
        {
            let compare = match mode.as_str() {
                "--dag-compact-pipeline" => runtime::dag::compact_pipeline_sweep,
                "--dag-compact-mixed-pipeline" => runtime::dag::compact_mixed_pipeline_sweep,
                "--dag-compact-reused-contexts" => runtime::dag::compact_reused_contexts_sweep,
                "--dag-compact-routed-pipeline" => runtime::dag::compact_routed_pipeline_sweep,
                _ => runtime::dag::compact_sync_sweep,
            };
            compare(route.as_ref(), tail == ["--reverse"], tail == ["--smoke"])?
        }
        [mode, slice, add, tail @ ..]
            if mode == "--dag-compact-mixed-links"
                && (tail.is_empty() || tail == ["--reverse"] || tail == ["--smoke"]) =>
        {
            runtime::dag::compact_mixed_links_sweep(
                slice.as_ref(),
                add.as_ref(),
                tail == ["--reverse"],
                tail == ["--smoke"],
            )?
        }
        [mode, route] if mode == "--dag-compact-wide" => {
            runtime::dag::compact_wide_sweep(route.as_ref(), false, false)?
        }
        [mode, route, flag]
            if mode == "--dag-compact-wide" && matches!(flag.as_str(), "--reverse" | "--smoke") =>
        {
            runtime::dag::compact_wide_sweep(
                route.as_ref(),
                flag == "--reverse",
                flag == "--smoke",
            )?
        }
        [mode, route, image, mib] if mode == "--dag-compact-arena" => {
            runtime::dag::compact_arena_check(route.as_ref(), arena_image(image)?, mib.parse()?)?
        }
        [mode, image, mib] if mode == "--dag-compact-arena-edge" => {
            runtime::dag::compact_arena_edge_check(arena_image(image)?, mib.parse()?)?
        }
        [mode, route] if mode == "--dag-compact-capacity" => {
            runtime::dag::capacity_sweep(route.as_ref(), false)?
        }
        [mode, route, flag] if mode == "--dag-compact-capacity" && flag == "--reverse" => {
            runtime::dag::capacity_sweep(route.as_ref(), true)?
        }
        [mode, route] if mode == "--dag-compact-reports" => {
            runtime::dag::report_sweep(route.as_ref(), false)?
        }
        [mode, route, flag] if mode == "--dag-compact-reports" && flag == "--reverse" => {
            runtime::dag::report_sweep(route.as_ref(), true)?
        }
        [mode, route, tail @ ..]
            if mode == "--dag-compact-profiles"
                && (tail.is_empty() || tail == ["--reverse"] || tail == ["--smoke"]) =>
        {
            runtime::dag::compact_profiles_sweep(
                route.as_ref(),
                tail == ["--reverse"],
                tail == ["--smoke"],
            )?
        }
        [mode, route, tail @ ..] if mode == "--dag-compact-alternating" => {
            let cfg = runtime::dag::AlternatingConfig::parse(tail)?;
            runtime::dag::compact_alternating_sweep(route.as_ref(), cfg)?
        }
        [mode, route, tail @ ..]
            if mode == "--dag-compact-setup"
                && (tail.is_empty() || tail == ["--reverse"] || tail == ["--smoke"]) =>
        {
            runtime::dag::compact_setup_sweep(
                route.as_ref(),
                tail == ["--reverse"],
                tail == ["--smoke"],
            )?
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
        [mode, route, add] if mode == "--dag-compact-trains" => {
            runtime::dag::compact_train_sweep(route.as_ref(), add.as_ref(), false)?
        }
        [mode, route, add, flag] if mode == "--dag-compact-trains" && flag == "--reverse" => {
            runtime::dag::compact_train_sweep(route.as_ref(), add.as_ref(), true)?
        }
        [mode, route, add] if mode == "--dag-compact-branches" => {
            runtime::dag::compact_branch_sweep(route.as_ref(), add.as_ref(), false)?
        }
        [mode, route, add, flag] if mode == "--dag-compact-branches" && flag == "--reverse" => {
            runtime::dag::compact_branch_sweep(route.as_ref(), add.as_ref(), true)?
        }
        [mode, route, add] if mode == "--dag-compact-planned-sync" => {
            runtime::dag::compact_planned_sync_sweep(route.as_ref(), add.as_ref(), false)?
        }
        [mode, route, add, flag] if mode == "--dag-compact-planned-sync" && flag == "--reverse" => {
            runtime::dag::compact_planned_sync_sweep(route.as_ref(), add.as_ref(), true)?
        }
        [mode, route, add] if mode == "--dag-compact-planned" => {
            runtime::dag::compact_planned_sweep(route.as_ref(), add.as_ref(), false)?
        }
        [mode, route, add, flag] if mode == "--dag-compact-planned" && flag == "--reverse" => {
            runtime::dag::compact_planned_sweep(route.as_ref(), add.as_ref(), true)?
        }
        [mode, route, add] if mode == "--dag-compact-independent" => {
            runtime::dag::compact_independent_sweep(route.as_ref(), add.as_ref(), false)?
        }
        [mode, route, add, flag] if mode == "--dag-compact-independent" && flag == "--reverse" => {
            runtime::dag::compact_independent_sweep(route.as_ref(), add.as_ref(), true)?
        }
        [mode, route, add] if mode == "--dag-compact-fusion" => {
            runtime::dag::compact_fusion_sweep(route.as_ref(), add.as_ref(), false)?
        }
        [mode, route, add, flag] if mode == "--dag-compact-fusion" && flag == "--reverse" => {
            runtime::dag::compact_fusion_sweep(route.as_ref(), add.as_ref(), true)?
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
        [mode] if mode == "--stock-sram-preflight" => runtime::stock_sram_preflight()?,
        [mode] if mode == "--probe-p2p" => runtime::probe_p2p()?,
        [mode] if mode == "--probe-dmabuf" => runtime::probe_dmabuf()?,
        [mode] if mode == "--probe" => runtime::probe()?,
        [mode] if mode == "--signals" => runtime::signals(false)?,
        [mode] if mode == "--fence" => runtime::signals(true)?,
        [mode] if mode == "--copy" => runtime::roundtrip()?,
        [mode] if mode == "--canary" => runtime::gemms(true)?,
        [mode] if mode == "--gemm" => runtime::gemms(false)?,
        [mode] if mode == "--geometry" => runtime::geometry()?,
        [mode] if mode == "--fp32" => runtime::fp32_sweep()?,
        [mode, path] if mode == "--dag" => runtime::dag::sweep(path.as_ref())?,
        [mode, add, placement, tail @ ..]
            if mode == "--dag-sram-placement"
                && matches!(placement.as_str(), "--full-sram" | "--stock-sram")
                && (tail.is_empty() || tail == ["--reverse"]) =>
        {
            let arm = if placement == "--stock-sram" {
                runtime::dag::SramPlacement::Stock
            } else {
                runtime::dag::SramPlacement::Full
            };
            runtime::dag::sram_placement_sweep(add.as_ref(), arm, tail == ["--reverse"])?
        }
        [mode, add, route, sub, tail @ ..]
            if matches!(mode.as_str(), "--dag-tpc-coverage" | "--dag-tpc-pack")
                && (tail.is_empty() || tail == ["--reverse"]) =>
        {
            let sweep = if mode == "--dag-tpc-pack" {
                runtime::dag::tpc_packing_sweep
            } else {
                runtime::dag::tpc_coverage_sweep
            };
            sweep(
                add.as_ref(),
                route.as_ref(),
                sub.as_ref(),
                tail == ["--reverse"],
            )?
        }
        [mode, add, route, tail @ ..]
            if mode == "--dag-tpc-window" && (tail.is_empty() || tail == ["--reverse"]) =>
        {
            runtime::dag::tpc_window_sweep(add.as_ref(), route.as_ref(), tail == ["--reverse"])?
        }
        [mode, add, route, tail @ ..]
            if mode == "--dag-tpc-fetch" && (tail.is_empty() || tail == ["--reverse"]) =>
        {
            runtime::dag::tpc_fetch_sweep(add.as_ref(), route.as_ref(), tail == ["--reverse"])?
        }
        [mode, add, route] if mode == "--dag-tpc-trains" => {
            runtime::dag::tpc_train_sweep(add.as_ref(), route.as_ref(), false)?
        }
        [mode, add, route, flag] if mode == "--dag-tpc-trains" && flag == "--reverse" => {
            runtime::dag::tpc_train_sweep(add.as_ref(), route.as_ref(), true)?
        }
        [mode, path] if mode == "--dag-matrix-runs" => {
            runtime::dag::matrix_run_sweep(path.as_ref(), false)?
        }
        [mode, path, flag] if mode == "--dag-matrix-runs" && flag == "--reverse" => {
            runtime::dag::matrix_run_sweep(path.as_ref(), true)?
        }
        [mode, path] if mode == "--dag-long-runs" => {
            runtime::dag::long_run_sweep(path.as_ref(), false)?
        }
        [mode, path, flag] if mode == "--dag-long-runs" && flag == "--reverse" => {
            runtime::dag::long_run_sweep(path.as_ref(), true)?
        }
        [mode, path] if mode == "--dag-pipeline" => {
            runtime::dag::pipeline_sweep(path.as_ref(), false, false)?
        }
        [mode, path, flag]
            if mode == "--dag-pipeline" && matches!(flag.as_str(), "--reverse" | "--smoke") =>
        {
            runtime::dag::pipeline_sweep(path.as_ref(), flag == "--reverse", flag == "--smoke")?
        }
        [mode, path] if mode == "--dag-long-pipeline" => {
            runtime::dag::long_pipeline_sweep(path.as_ref(), false, false)?
        }
        [mode, path, flag]
            if mode == "--dag-long-pipeline"
                && matches!(flag.as_str(), "--reverse" | "--smoke") =>
        {
            runtime::dag::long_pipeline_sweep(
                path.as_ref(),
                flag == "--reverse",
                flag == "--smoke",
            )?
        }
        [mode, path] if mode == "--dag-reduction-pipeline" => {
            runtime::dag::reduction_pipeline_sweep(path.as_ref(), false, false)?
        }
        [mode, path, flag]
            if mode == "--dag-reduction-pipeline"
                && matches!(flag.as_str(), "--reverse" | "--smoke") =>
        {
            runtime::dag::reduction_pipeline_sweep(
                path.as_ref(),
                flag == "--reverse",
                flag == "--smoke",
            )?
        }
        [mode, path] if mode == "--dag-short-programs" => {
            runtime::dag::short_program_sweep(path.as_ref(), false)?
        }
        [mode, path, flag] if mode == "--dag-short-programs" && flag == "--reverse" => {
            runtime::dag::short_program_sweep(path.as_ref(), true)?
        }
        [mode, path] if mode == "--dag-adjacent" => {
            runtime::dag::adjacent_sweep(path.as_ref(), false)?
        }
        [mode, path, flag] if mode == "--dag-adjacent" && flag == "--reverse" => {
            runtime::dag::adjacent_sweep(path.as_ref(), true)?
        }
        [mode, path] if mode == "--dag-wide-pairs" => {
            runtime::dag::wide_pair_sweep(path.as_ref(), false)?
        }
        [mode, path, flag] if mode == "--dag-wide-pairs" && flag == "--reverse" => {
            runtime::dag::wide_pair_sweep(path.as_ref(), true)?
        }
        [mode, path] if mode == "--dag-planned-sync" => {
            runtime::dag::planned_sync_sweep(path.as_ref(), false)?
        }
        [mode, path, flag] if mode == "--dag-planned-sync" && flag == "--reverse" => {
            runtime::dag::planned_sync_sweep(path.as_ref(), true)?
        }
        [mode, path] if mode == "--dag-branches" => {
            runtime::dag::branch_sweep(path.as_ref(), false)?
        }
        [mode, path, flag] if mode == "--dag-branches" && flag == "--reverse" => {
            runtime::dag::branch_sweep(path.as_ref(), true)?
        }
        [mode, path] if mode == "--dag-planned" => {
            runtime::dag::planned_sweep(path.as_ref(), false)?
        }
        [mode, path, flag] if mode == "--dag-planned" && flag == "--reverse" => {
            runtime::dag::planned_sweep(path.as_ref(), true)?
        }
        [mode, path] if mode == "--dag-independent" => {
            runtime::dag::independent_sweep(path.as_ref(), false)?
        }
        [mode, path, flag] if mode == "--dag-independent" && flag == "--reverse" => {
            runtime::dag::independent_sweep(path.as_ref(), true)?
        }
        [mode, path] if mode == "--dag-fusion" => runtime::dag::fusion_sweep(path.as_ref(), false)?,
        [mode, path, flag] if mode == "--dag-fusion" && flag == "--reverse" => {
            runtime::dag::fusion_sweep(path.as_ref(), true)?
        }
        [mode, path] if mode == "--dag-large" => runtime::dag::large_sweep(path.as_ref())?,
        [mode, add, special, table] if mode == "--dag-resident" => {
            runtime::dag::resident_sweep(add.as_ref(), special.as_ref(), table.as_ref())?
        }
        [mode, path] if mode == "--dag-slices" => runtime::dag::slices(path.as_ref())?,
        [mode, path] if mode == "--chain" => runtime::chain(path.as_ref())?,
        [mode, path] if mode == "--chain-batch" => runtime::dag::chain_sweep(path.as_ref(), false)?,
        [mode, path, flag] if mode == "--chain-batch" && flag == "--reverse" => {
            runtime::dag::chain_sweep(path.as_ref(), true)?
        }
        [mode, path] if mode == "--overlap" => runtime::overlap(path.as_ref())?,
        [mode] if mode == "--tpc-preflight" => runtime::tpc_preflight()?,
        [mode] if mode == "--tpc-boot" => runtime::tpc_engine(None)?,
        [mode, path] if mode == "--tpc" => runtime::tpc_engine(Some(path.as_ref()))?,
        [mode] if mode == "--edma-preflight" => runtime::edma_preflight()?,
        [mode] if mode == "--edma-boot" => runtime::edma_engine(true)?,
        [mode] if mode == "--edma" => runtime::edma_engine(false)?,
        [mode] if mode == "--sched-mixed-preflight" => runtime::scheduler_mixed_preflight()?,
        [mode, path] if mode == "--tpc-typed-preflight" => {
            runtime::typed_tpc_preflight(path.as_ref())?
        }
        [mode, path, options @ ..] if mode == "--sched-mixed" || mode == "--tpc-typed" => {
            let trial = match options.first().map(|s| s.as_str()) {
                None => runtime::MixedTrial::Full { reverse: false },
                Some("--single") => runtime::MixedTrial::Single,
                Some("--short") => runtime::MixedTrial::Short,
                Some("--wrap") => runtime::MixedTrial::Wrap,
                Some("--stress") => runtime::MixedTrial::Stress,
                Some("--reverse") => runtime::MixedTrial::Full { reverse: true },
                _ => return Err("unknown scheduler trial".into()),
            };
            if options.len() > 1 {
                return Err("expected at most one trial".into());
            }
            if mode == "--tpc-typed" {
                runtime::typed_tpc(path.as_ref(), trial)?
            } else {
                runtime::scheduler_mixed(path.as_ref(), trial)?
            }
        }
        [mode] if mode == "--sched-mixed-steps" => runtime::scheduler_mixed_steps()?,
        [mode] if mode == "--sched-mixed-audit" => runtime::scheduler_mixed_audit()?,
        [mode] if mode == "--sched-preflight" => runtime::scheduler_preflight()?,
        [mode] if mode == "--sched-boot" => runtime::scheduler(true)?,
        [mode] if mode == "--sched" => runtime::scheduler(false)?,
        _ => {
            return Err(
                "usage: g2cf-direct --probe-p2p | --probe-dmabuf | --compiler-check | --compiler-live | --native-check | --native-tpc [--single] | --native-bench [ADD.bin ADD-MUL.bin] [--reverse] | --dag-compact-report-preflight | --dag-compact-report-probe | --dag-compact-report-check | --dag-compact-report-mixed ROUTE.bin SPECIAL.bin H6 | --dag-compact-capacity SLICE.bin [--reverse] | --dag-compact-arena SLICE.bin <compact|reports|sram-b> MIB | --dag-compact-arena-edge <compact|reports|sram-b> MIB | --dag-compact-profiles SLICE.bin [--reverse|--smoke] | --dag-compact-alternating SLICE.bin [--stages N] [--products N] [--aux N] [--trains N] [--slots N] [--rows N] [--calls N] [--rounds N] [--spin-us N] [--smoke] [--reverse] | --dag-compact-setup SLICE.bin [--reverse|--smoke] | --dag-compact-short-programs SLICE.bin [--reverse|--smoke] | --dag-compact-pipeline-short SLICE.bin [--reverse|--smoke] | --dag-compact-sync SLICE.bin [--reverse|--smoke] | --dag-compact-pipeline SLICE.bin [--reverse|--smoke] | --dag-compact-routed-pipeline SLICE.bin [--reverse|--smoke] | --dag-compact-mixed-pipeline SLICE.bin [--reverse|--smoke] | --dag-compact-reused-contexts SLICE.bin [--reverse|--smoke] | --dag-compact-mixed-links SLICE.bin ADD.bin [--smoke|--reverse] | --dag-compact-wide SLICE.bin [--reverse|--smoke] | --dag-compact-reports SLICE.bin [--reverse] | --dag-compact-snapshots SLICE.bin | --dag-compact-queues SLICE.bin | --dag-compact-relays SLICE.bin ADD.bin | --dag-compact-trains SLICE.bin ADD.bin [--reverse] | --dag-compact-branches SLICE.bin ADD.bin [--reverse] | --dag-compact-planned-sync SLICE.bin ADD.bin [--reverse] | --dag-compact-planned SLICE.bin ADD.bin [--reverse] | --dag-compact-independent SLICE.bin ADD.bin [--reverse] | --dag-compact-fusion SLICE.bin ADD.bin [--reverse] | --dag-compact-windows SLICE.bin | --dag-compact-grouped SLICE.bin SPECIAL.bin H6 | --dag-route-slice SLICE.bin | --dag-reduction [ROUTE.bin] | --mme-preflight | --mme-v1-check | --mme-v1-preflight | --mme-v1 | --dag-compact-preflight | --dag-compact ROUTE.bin [SPECIAL.bin H6] | --mme-compact | --mme-v2 | --mme-trace | --special-check ADD CONTROL SPECIAL H6 | --h6-setup H6 | --special-control CONTROL | --special SPECIAL H6 | --bf16-silu-check TEXT H6 | --bf16-silu TEXT H6 | --special-vlm VLM_RMSNORM H6 | --dag-vlm-trains ADD VLM_RMSNORM H6 | --dag-vlm-window VLM_SLAB VLM_RMSNORM H6 | --dag-vlm ADD VLM_RMSNORM H6 | --preflight | --stock-sram-preflight | --dag-sram-placement ADD.bin <--full-sram|--stock-sram> [--reverse] | --probe | --signals | --fence | --copy | --canary | --gemm | --geometry | --fp32 | --dag ADD.bin | --dag-tpc-trains ADD.bin ROUTE.bin [--reverse] | --dag-tpc-fetch ADD.bin ROUTE.bin [--reverse] | --dag-tpc-window ADD.bin ROUTE.bin [--reverse] | --dag-tpc-coverage ADD.bin ROUTE.bin SUB.bin [--reverse] | --dag-tpc-pack ADD.bin ROUTE.bin SUB.bin [--reverse] | --dag-adjacent ADD.bin [--reverse] | --dag-wide-pairs ADD.bin [--reverse] | --dag-matrix-runs ADD.bin [--reverse] | --dag-short-programs ADD.bin [--reverse] | --dag-long-runs ADD.bin [--reverse] | --dag-pipeline ADD.bin [--reverse|--smoke] | --dag-long-pipeline ADD.bin [--reverse|--smoke] | --dag-reduction-pipeline ADD.bin [--smoke|--reverse] | --dag-planned-sync ADD.bin [--reverse] | --dag-branches ADD.bin [--reverse] | --dag-planned ADD.bin [--reverse] | --dag-independent ADD.bin [--reverse] | --dag-fusion ADD.bin [--reverse] | --dag-large ADD.bin | --dag-resident ADD.bin SPECIAL.bin H6 | --dag-slices PAIR.bin | --chain ADD.bin | --chain-batch PAIR.bin [--reverse] | --overlap COPY.bin | --tpc-preflight | --tpc-boot | --tpc COPY.bin | --edma-preflight | --edma-boot | --edma | --tpc-typed-preflight TEXT.bin | --tpc-typed TEXT.bin [--single|--short|--wrap|--stress|--reverse] | --sched-mixed ADD.bin [--single|--short|--wrap|--stress|--reverse] | --sched-mixed-preflight | --sched-mixed-audit | --sched-mixed-steps | --sched-preflight | --sched-boot | --sched".into(),
            );
        }
    }
    println!("PASS {}", args[0]);
    Ok(())
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn arena_image(name: &str) -> Result<g2cf_exec::runtime::dag::ArenaImage, String> {
    use g2cf_exec::runtime::dag::ArenaImage;
    match name {
        "compact" => Ok(ArenaImage::Compact),
        "reports" => Ok(ArenaImage::Reports),
        "sram-b" => Ok(ArenaImage::SramB),
        _ => Err("expected compact, reports or sram-b".into()),
    }
}
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() {
    eprintln!("Direct-SCAL requires Linux x86_64");
    std::process::exit(1);
}
