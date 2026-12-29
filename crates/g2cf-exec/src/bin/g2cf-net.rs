// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room CLI for Gaudi 2 multi-card scale-up NIC WTD transport,
//! zero-`libibverbs` connection setup, mid-step cross-card wait, error recovery,
//! and raw UMR `DB_FIFO` benchmarking.
use g2cf_exec::runtime::collective::{
    collectives, nic_card, nic_wtd, order_stress, prog_check, prog_exchange, qprobe,
};
use std::env;
use std::process::ExitCode;

fn usage() {
    eprintln!(
        "Usage: g2cf-net [OPTIONS] <COMMAND>\n\
         \n\
         Options:\n\
           --modules M0[,M1,...]       Comma-separated HLS2 module IDs (one for single-card commands, 2..=4 by default)\n\
           --qualify-5-8               Opt into unqualified five- to eight-card prog-exchange only (pinned images)\n\
           --wtd-sha HEX               Override expected eng_g2cf_nic_scale_up.bin SHA-256\n\
           --reps N                    Repetition count for single-card-check or nic-prog-check (default 3)\n\
           --hw-mask HEX               Scale-up HW port mask for single-card-check (default 0x00380000 = ports 19..21)\n\
           --with-monitor              Also test arming & retiring valid-target private SM2 monitors in single-card-check\n\
           --hw-port P                 Internal scale-up HW port for nic-qprobe / nic-prog-check (default 19; excludes external 8,22,23)\n\
           --with-hbm                  Enable optional Q2 CQ4 HBM fetch & timestamp stages in nic-qprobe (default: Q1 only)\n\
           --dry-run                   Print nic-qprobe, order-stress, nic-prog-check, or prog-exchange plan without opening any card or library\n\
           --run 1|2|3|4|smoke         Preset run for order-stress (runs 1..4 = 103,552 exchanges total; default 1)\n\
           --mode MODE                 Mode for prog-exchange: one-way, both-ways, fan-in, or all-to-all (default all-to-all)\n\
           --sizes B1,B2,...           Comma-separated byte sizes per peer for prog-exchange (default 4096,14336,57344,65536,65537,262144)\n\
           --waiter edma|dag-edma|tpc|mme|compact       Reader for prog-exchange (default edma). Joined readers use symmetric sends, default 8 steps of 4096,14336,57344 bytes, multiples of 256 only. MME up to 65536 bytes. Loaded trials up to 12 steps.\n\
           --exchange-waiter mme0|edma0  Joined arrival queue (default mme0, edma0 is unqualified on silicon)\n\
           --check-images              Verify joined SCAL configuration and binary pins too (with --dry-run)\n\
           --mme-plain                 Use plain lists for --waiter mme or compact (default tiled).\n\
           --two-in-flight             Signal both exchanges before either wait (TPC, exactly two steps)\n\
           --arrival-trace-mib 2|8     Trace CP0 relay, arrival checks and TPC copy ranks (--waiter tpc, up to 12 steps).\n\
           --breakdown                 Time direct and NIC-local controls, 64 B, 14 and 56 KiB all-to-all and reversed 14 KiB submission (standalone eDMA).\n\
           --endurance                 Cycle and replace 24 joined eDMA slots, with local TPC work (104400 all-to-all exchanges, default 120 s). Dry mode replays the full run.\n\
           --chain                     Chain sends computed from the previous receive on fixed ping-pong buffers, repeated in one session (--waiter tpc or mme, default 200 steps of 2048,8192,35840 bytes, optional --load). Dry mode replays up to 200 launches. Exit 5 = time budget ended early.\n\
           --launches N                Launches of every --chain size (default 100, max 100000)\n\
           --soak-s SEC                Time in which --chain may start launches (default 120, 5..=21600). --timeout-s limits each launch.\n\
           --collectives               Run joined multi-card collective patterns (broadcast, send-recv, reduce-scatter, fixed-order FP32/BF16 all-reduce) over #175 sizes (default 2048..=9437184 B, 4 steps) with local single-card controls\n\
           --pattern PATTERN           Pattern filter for --collectives: all (default), broadcast, send-recv, reduce-scatter-fp32, reduce-scatter-bf16, all-reduce-fp32, all-reduce-bf16, hw-reduce-fp32, or hw-reduce-bf16 (hardware ADD requires two cards)\n\
           --load                      Compare idle with independent TPC HBM copies and MME products (TPC/MME, up to 12 steps)\n\
           --load-tpc-only             Compare idle with a timestamped 8 MiB TPC copy (--waiter tpc, up to 12 steps)\n\
           --report                    Print structured REPORT host phase timings (arm/pre/drain/post/clear/total) on joined prog-exchange readers\n\
           --device-span               Opt into 50 MHz MME CP0 entry/exit timestamps and print DEVICE_SPAN lines on joined prog-exchange readers\n\
           --steady-runs N             Run N consecutive verified launches per case (1..=16; iter 0 = full audit, iter 1..N = steady-state audit; requires --report)\n\
           --wait-armed                Wait until every active port arms slot 0 before first trigger (default ON for prog-exchange; opt-in for nic-prog-check)\n\
           --no-wait-armed             Start immediately after LAUNCH without waiting for first slot arm (alias: --start-immediately)\n\
           --pace-us US                On-card inter-exchange pace delay in microseconds via LIN_DMA (0..=180, e.g. 0, 10, 40; default 0)\n\
           --timeout-s SEC             Hard wall-clock deadline in seconds for order-stress (default 60) or nic-prog-check/prog-exchange (default 30), range 5..=120\n\
           --stop-on-violation         Stop order-stress after the first batch with a violation (default: count all)\n\
           --steps N                   Step count: 1..=64 for nic-qprobe (default 16), 1..=512 for prog-exchange (200 eDMA, 8 TPC/MME, 2 paired)\n\
           --lengths L1,L2,...         Comma-separated Q2 HBM program lengths in bytes (requires --with-hbm; default 128,4096,16384,65536,131072)\n\
           --hold-ms MS                Wait-proof hold time in ms before raising trigger SOB in nic-qprobe / nic-prog-check (default 20)\n\
           --timeout-ms MS             Per-stage timeout in ms for nic-qprobe (default 1000, range 100..=3000)\n\
         \n\
         Commands:\n\
           preflight         Offline verify nic-wtd.json, firmware pin, and zero libibverbs/Synapse\n\
           single-card-check Single-card, zero-links setup + teardown check (repeated --reps times)\n\
           nic-qprobe        Single-card, zero-wire Q1 (self-arming SM2 monitor) probe (+ optional --with-hbm Q2 CQ4 HBM fetch); exits 0=YES 2=NO 3=INCONCLUSIVE 4=NOT_DRAINED\n\
           nic-prog-check    Single-card, zero-wire nic-up-prog (CAP_WTD_PROG) 512-exchange ring refill + re-registration + 50 MHz card-clock test; exits 0=PASS 2=FAIL 3=HW_ERROR 4=NOT_DRAINED\n\
           prog-exchange     Multi-card (2..=4 by default) card-started wire exchanges on nic-up-prog (one-way, both-ways, fan-in, all-to-all; 200 chained steps, zero host steps, 50 MHz card clock); exits 0=PASS 2=FAIL 3=HW_ERROR 4=NOT_DRAINED\n\
           order-stress      Two-card payload-before-SOB ordering stress test on existing nic-up-wtd (0d277545) with on-card eDMA consumer + proven HBM load overlap; exits 0=PASS 2=VIOLATION 3=HW_ERROR 4=NOT_DRAINED 5=INCONCLUSIVE\n\
           arc-selftest      No-links dual/multi-card SCAL boot, NIC ARC auth+bind-probe, HBM/SRAM/eDMA check\n\
           audit             Live link proof, port-mask verification, ARC auth+bind probe, non-interference\n\
           ping              Smallest-first (64B/128B/4KiB) bit-for-bit across all directed peer links\n\
           sweep             HBM->HBM 1-port & 3-port striped sweep (64B..12MiB)\n\
           sram              Direct 48 MiB on-die SRAM->SRAM RDMA (zero HBM round-trips)\n\
           reduce            In-flight NIC hardware FP32 ADD and BF16 ADD reduction\n\
           bench-raw-db      2-card A/B benchmark: NIC ARC WTD vs Raw Host SWQ/RWQ + UMR DB_FIFO\n\
           midstep           Zero-host-roundtrip Compute Phase 1 -> NIC WTD -> Remote SOB -> Compute Phase 2\n\
           allgather         2..=4-card 3-port striped AllGather (HBM & direct 48 MiB SRAM)\n\
           alltoall          2..=4-card 3-port striped AllToAll (HBM & direct 48 MiB SRAM)\n\
           allreduce         2..=4-card HBM AllReduce (1-hop N=2, 2-phase RS+AG N=3..4, FP32 & BF16)\n\
           midstep-allreduce Zero-host-roundtrip symmetric Compute Phase 1 -> AllReduce -> Compute Phase 2\n\
           pcie-p2p-one      PCIe P2P dma-buf: exactly 1x 4 KiB READ, single direction (EXP -> IMP)\n\
           pcie-p2p-read     PCIe P2P dma-buf: READs only (HBM 4KiB..16MiB + SRAM 4KiB..4MiB, EXP -> IMP)\n\
           pcie-p2p-write    PCIe P2P dma-buf: WRITEs only (HBM 4KiB..16MiB, IMP -> EXP)\n\
           error-recovery    Fault injection, hardware syndrome decode, QP reset + REBIND_QPN recovery\n\
           peer-timeout      Mid-step peer-death timeout, poison preservation, clean dual-card drain\n\
           run-a             Combined audit (before/during/after 24-port) followed by ping\n\
           run-b             Combined transport suite (sweep/sram/reduce/bench-raw-db/midstep + fault tests)\n\
           all               Run audit, ping, sweep, sram, reduce, midstep, error-recovery, peer-timeout"
    );
}

fn parse_modules(s: &str) -> Result<Vec<u8>, String> {
    s.split(',')
        .map(|part| {
            part.trim()
                .parse::<u8>()
                .map_err(|_| format!("invalid module_id '{part}'"))
        })
        .collect()
}

fn parse_u32_hex_or_dec(s: &str) -> Result<u32, String> {
    let trimmed = s.trim();
    if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).map_err(|_| format!("invalid hex value '{s}'"))
    } else {
        trimmed
            .parse::<u32>()
            .map_err(|_| format!("invalid integer value '{s}'"))
    }
}

fn run() -> Result<ExitCode, Box<dyn std::error::Error>> {
    nic_card::install_graceful_shutdown();
    let mut args = env::args().skip(1);
    let mut modules: Option<Vec<u8>> = None;
    let mut wtd_sha: Option<String> = None;
    let mut reps: u32 = 3;
    let mut hw_mask: u32 = 0x0038_0000;
    let mut with_monitor = false;
    let mut hw_port: u8 = 19;
    let mut with_hbm = false;
    let mut dry_run = false;
    let mut scale = prog_exchange::ExchangeScale::Standard;
    let mut steps_opt: Option<u32> = None;
    let mut qprobe_lengths: Option<Vec<u32>> = None;
    let mut hold_ms: u64 = 20;
    let mut timeout_ms: u64 = 1000;
    let mut stress_run = order_stress::StressRun::Run1;
    let mut exch_mode = prog_exchange::ExchangeMode::AllToAll;
    let mut exch_sizes: Option<Vec<u32>> = None;
    let mut waiter = None;
    let mut exchange_waiter = None;
    let mut mme_plain = false;
    let mut pair = false;
    let mut load = false;
    let mut arrival_mib = None;
    let mut breakdown = false;
    let mut endurance = false;
    let mut chain = false;
    let mut launches = None;
    let mut soak_secs = None;
    let mut collectives_mode = false;
    let mut collective_pattern = prog_exchange::CollectivePattern::All;
    let mut collective_pattern_set = false;
    let mut trace_copy = false;
    let mut check_images = false;
    let mut print_report = false;
    let mut device_span = false;
    let mut steady_runs: u32 = 1;
    let mut wait_armed_opt: Option<bool> = None;
    let mut pace_us: u32 = 0;
    let mut timeout_s: Option<u64> = None;
    let mut stop_on_violation = false;
    let mut cmd: Option<String> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                usage();
                return Ok(ExitCode::SUCCESS);
            }
            "--modules" => {
                let val = args.next().ok_or("--modules requires a comma-separated list")?;
                modules = Some(parse_modules(&val)?);
            }
            "--wtd-sha" => {
                wtd_sha = Some(args.next().ok_or("--wtd-sha requires a 64-hex digest")?);
            }
            "--reps" => {
                let val = args.next().ok_or("--reps requires an integer")?;
                reps = val.parse::<u32>().map_err(|_| format!("invalid --reps '{val}'"))?;
            }
            "--hw-mask" => {
                let val = args.next().ok_or("--hw-mask requires a hex or decimal mask")?;
                hw_mask = parse_u32_hex_or_dec(&val)?;
            }
            "--with-monitor" => {
                with_monitor = true;
            }
            "--hw-port" => {
                let val = args.next().ok_or("--hw-port requires a port number 0..23")?;
                hw_port = val.parse::<u8>().map_err(|_| format!("invalid --hw-port '{val}'"))?;
            }
            "--with-hbm" => {
                with_hbm = true;
            }
            "--qualify-5-8" => scale = prog_exchange::ExchangeScale::QualifyFiveToEight,
            "--dry-run" => {
                dry_run = true;
            }
            "--steps" => {
                let val = args.next().ok_or("--steps requires an integer")?;
                steps_opt = Some(val.parse::<u32>().map_err(|_| format!("invalid --steps '{val}'"))?);
            }
            "--mode" => {
                let val = args.next().ok_or("--mode requires one-way, both-ways, fan-in, or all-to-all")?;
                exch_mode = prog_exchange::ExchangeMode::parse(&val)?;
            }
            "--sizes" => {
                let val = args.next().ok_or("--sizes requires comma-separated byte sizes")?;
                let parsed: Result<Vec<u32>, String> =
                    val.split(',').map(parse_u32_hex_or_dec).collect();
                exch_sizes = Some(parsed?);
            }
            "--exchange-waiter" => {
                if exchange_waiter.is_some() {
                    return Err("duplicate --exchange-waiter".into());
                }
                exchange_waiter = Some(match args.next().as_deref() {
                    Some("mme0") => "mme0",
                    Some("edma0") => "edma0",
                    _ => return Err("--exchange-waiter expects mme0 or edma0".into()),
                });
            }
            "--waiter" => {
                waiter = Some(match args.next().as_deref() {
                    Some("tpc") => "tpc",
                    Some("edma") => "edma",
                    Some("dag-edma") => "dag-edma",
                    Some("mme") => "mme",
                    Some("compact") => "compact",
                    _ => return Err("--waiter expects tpc, dag-edma, mme, compact or edma".into()),
                });
            }
            "--mme-plain" => mme_plain = true,
            "--two-in-flight" => pair = true,
            "--arrival-trace-mib" => {
                arrival_mib = Some(args.next().ok_or("--arrival-trace-mib requires 2 or 8")?.parse::<u32>()?);
            }
            "--breakdown" => breakdown = true,
            "--endurance" => endurance = true,
            "--chain" => chain = true,
            "--launches" => {
                let val = args.next().ok_or("--launches requires a count")?;
                launches = Some(val.parse::<u32>().map_err(|_| format!("invalid --launches '{val}'"))?);
            }
            "--soak-s" => {
                let val = args.next().ok_or("--soak-s requires seconds")?;
                soak_secs = Some(val.parse::<u64>().map_err(|_| format!("invalid --soak-s '{val}'"))?);
            }
            "--collectives" => collectives_mode = true,
            "--pattern" => {
                let val = args.next().ok_or("--pattern requires all, broadcast, send-recv, reduce-scatter-fp32, reduce-scatter-bf16, all-reduce-fp32, all-reduce-bf16, hw-reduce-fp32, or hw-reduce-bf16 (hardware ADD requires two cards)")?;
                collective_pattern = prog_exchange::CollectivePattern::parse(&val)?;
                collective_pattern_set = true;
            }
            "--load" => load = true,
            "--load-tpc-only" => trace_copy = true,
            "--report" => print_report = true,
            "--device-span" => device_span = true,
            "--steady-runs" => {
                let val = args.next().ok_or("--steady-runs requires an integer in 1..=16")?;
                steady_runs = val.parse::<u32>().map_err(|_| format!("invalid --steady-runs '{val}'"))?;
            }
            "--check-images" => check_images = true,
            "--wait-armed" => {
                wait_armed_opt = Some(true);
            }
            "--no-wait-armed" | "--start-immediately" => {
                wait_armed_opt = Some(false);
            }
            "--pace-us" => {
                let val = args.next().ok_or("--pace-us requires microseconds (0..=180)")?;
                pace_us = val.parse::<u32>().map_err(|_| format!("invalid --pace-us '{val}'"))?;
            }
            "--lengths" => {
                let val = args.next().ok_or("--lengths requires comma-separated byte sizes")?;
                let parsed: Result<Vec<u32>, String> = val
                    .split(',')
                    .map(parse_u32_hex_or_dec)
                    .collect();
                qprobe_lengths = Some(parsed?);
            }
            "--hold-ms" => {
                let val = args.next().ok_or("--hold-ms requires milliseconds")?;
                hold_ms = val.parse::<u64>().map_err(|_| format!("invalid --hold-ms '{val}'"))?;
            }
            "--timeout-ms" => {
                let val = args.next().ok_or("--timeout-ms requires milliseconds")?;
                timeout_ms = val.parse::<u64>().map_err(|_| format!("invalid --timeout-ms '{val}'"))?;
            }
            "--run" => {
                let val = args.next().ok_or("--run requires 1, 2, 3, 4, or smoke")?;
                stress_run = order_stress::StressRun::parse(&val)?;
            }
            "--timeout-s" => {
                let val = args.next().ok_or("--timeout-s requires seconds (5..=120)")?;
                timeout_s = Some(val.parse::<u64>().map_err(|_| format!("invalid --timeout-s '{val}'"))?);
            }
            "--stop-on-violation" => {
                stop_on_violation = true;
            }
            other if !other.starts_with('-') && cmd.is_none() => {
                cmd = Some(other.to_owned());
            }
            other => return Err(format!("unexpected argument '{other}'").into()),
        }
    }

    let cmd = cmd.ok_or("missing command (use --help)")?;
    let sha = wtd_sha.as_deref();
    if collective_pattern.hardware_add() && modules.as_ref().is_some_and(|m| m.len() != 2) {
        return Err("hardware ADD requires exactly two cards".into());
    }
    if scale == prog_exchange::ExchangeScale::QualifyFiveToEight {
        if cmd!="prog-exchange" || !modules.as_ref().is_some_and(|m| (5..=8).contains(&m.len()))
            || endurance || breakdown || wtd_sha.is_some() {
            return Err("--qualify-5-8 requires prog-exchange, five to eight modules and pinned images, without --endurance or --breakdown".into());
        }
        eprintln!("QUALIFICATION five to eight cards is unproven on hardware");
    } else if cmd=="prog-exchange" && modules.as_ref().is_some_and(|m| (5..=8).contains(&m.len())) {
        return Err("five to eight cards require --qualify-5-8 (unqualified on hardware)".into());
    }
    if arrival_mib.is_some() && (waiter!=Some("tpc") || trace_copy || pair || load || breakdown || endurance) {
        return Err("--arrival-trace-mib requires --waiter tpc without other load or pairing options".into());
    }
    if breakdown && (cmd!="prog-exchange" || waiter.is_some_and(|w| w!="edma") ||
        endurance || exch_sizes.is_some() || pair || load || trace_copy || mme_plain) {
        return Err("--breakdown fixes the standalone eDMA path and size sweep for prog-exchange".into());
    }
    if endurance {
        if waiter.is_some_and(|w| w != "dag-edma") || steps_opt.is_some() || exch_sizes.is_some()
            || pair || load || trace_copy || mme_plain {
            return Err("--endurance fixes the joined eDMA reader, sizes, steps and local work".into());
        }
        waiter = Some("dag-edma");
    }
    if (launches.is_some() || soak_secs.is_some()) && !chain {
        return Err("--launches and --soak-s require --chain".into());
    }
    if chain {
        if cmd != "prog-exchange" || !matches!(waiter, None | Some("tpc" | "mme")) || exchange_waiter.is_some()
            || endurance || breakdown || collectives_mode || pair || trace_copy || mme_plain
            || arrival_mib.is_some() || print_report || device_span || steady_runs != 1
            || scale != prog_exchange::ExchangeScale::Standard
        {
            return Err("--chain requires prog-exchange on two to four cards with --waiter tpc or mme, and accepts only --steps, --sizes, --load, --launches, --soak-s, --timeout-s, --dry-run and --check-images".into());
        }
        waiter = waiter.or(Some("tpc"));
    }
    if collective_pattern_set && !collectives_mode {
        return Err("--pattern requires --collectives".into());
    }
    if collectives_mode
        && (cmd != "prog-exchange"
            || waiter.is_some()
            || endurance
            || breakdown
            || pair
            || load
            || trace_copy
            || mme_plain
            || arrival_mib.is_some())
    {
        return Err("--collectives requires prog-exchange without --waiter, --endurance, --breakdown, --load, --two-in-flight, or trace flags".into());
    }
    if exchange_waiter.is_some() && (cmd != "prog-exchange"
        || !matches!(waiter, Some("tpc" | "dag-edma" | "mme" | "compact"))
        || endurance || arrival_mib.is_some() || trace_copy || collectives_mode || breakdown)
    {
        return Err("--exchange-waiter requires a joined prog-exchange reader without trace, endurance, breakdown or collectives".into());
    }
    if check_images
        && (!dry_run
            || (!collectives_mode && !matches!(waiter, Some("tpc" | "dag-edma" | "mme" | "compact"))))
    {
        return Err("--check-images requires --dry-run and --collectives or --waiter tpc, dag-edma, mme or compact".into());
    }
    if trace_copy && (waiter!=Some("tpc") || pair || load) {
        return Err("--load-tpc-only requires --waiter tpc without --load or --two-in-flight".into());
    }
    if (waiter.is_some() || pair || load) && cmd != "prog-exchange" {
        return Err("--waiter, --two-in-flight and --load require prog-exchange".into());
    }
    if mme_plain && !matches!(waiter,Some("mme"|"compact")) {
        return Err("--mme-plain requires --waiter mme or compact".into());
    }
    if pair && waiter != Some("tpc") {
        return Err("--two-in-flight requires --waiter tpc".into());
    }
    if load && !matches!(waiter,Some("tpc"|"dag-edma"|"mme"|"compact")) {
        return Err("--load requires --waiter tpc, dag-edma, mme or compact".into());
    }
    if print_report || device_span || steady_runs != 1 {
        if cmd != "prog-exchange"
            || !matches!(waiter, Some("tpc" | "dag-edma" | "mme" | "compact"))
            || endurance
            || arrival_mib.is_some()
            || trace_copy
        {
            return Err("--report, --device-span and --steady-runs require prog-exchange with --waiter tpc, dag-edma, mme or compact (without --endurance, --arrival-trace-mib or --load-tpc-only)".into());
        }
        if steady_runs != 1 && !print_report {
            return Err("--steady-runs requires --report".into());
        }
        if !(1..=16).contains(&steady_runs) {
            return Err("--steady-runs must be in 1..=16".into());
        }
    }
    if cmd == "preflight" {
        nic_wtd::run_preflight(sha)?;
        return Ok(ExitCode::SUCCESS);
    }
    if cmd == "nic-qprobe" {
        let module_id = match &modules {
            Some(m) if m.len() == 1 => m[0],
            None if dry_run => 0,
            _ => return Err("nic-qprobe requires exactly 1 module (--modules M) unless --dry-run is set".into()),
        };
        let qprobe_steps = steps_opt.unwrap_or(16);
        let mut qcfg = qprobe::QprobeConfig {
            module_id,
            hw_port,
            with_hbm,
            dccm_steps: qprobe_steps,
            hbm_fenced_steps: qprobe_steps,
            wait_hold_ms: hold_ms,
            timeout_ms,
            dry_run,
            wtd_sha,
            ..qprobe::QprobeConfig::default()
        };
        if let Some(lens) = qprobe_lengths {
            qcfg.hbm_lengths = lens;
        }
        let outcome = qprobe::run_nic_qprobe(qcfg)?;
        return Ok(ExitCode::from(outcome.exit_code()));
    }
    if cmd == "nic-prog-check" {
        let module_id = match &modules {
            Some(m) if m.len() == 1 => m[0],
            None if dry_run => 0,
            _ => {
                return Err(
                    "nic-prog-check requires exactly 1 module (--modules M) unless --dry-run is set"
                        .into(),
                );
            }
        };
        let pcfg = prog_check::ProgCheckConfig {
            module_id,
            hw_port,
            reps,
            wait_hold_ms: hold_ms,
            timeout_secs: timeout_s.unwrap_or(30),
            wait_armed: wait_armed_opt.unwrap_or(false),
            pace_us,
            dry_run,
            prog_sha: wtd_sha,
        };
        let outcome = prog_check::run_nic_prog_check(pcfg)?;
        return Ok(ExitCode::from(outcome.exit_code()));
    }
    if cmd == "prog-exchange" {
        let mods = match modules {
            Some(m) => m,
            None if dry_run && collective_pattern.hardware_add() => vec![0, 1],
            None if dry_run => match exch_mode {
                prog_exchange::ExchangeMode::OneWay | prog_exchange::ExchangeMode::BothWays => {
                    vec![0, 1]
                }
                prog_exchange::ExchangeMode::FanIn => vec![0, 1, 2],
                prog_exchange::ExchangeMode::AllToAll => vec![0, 1, 2, 3],
            },
            None => {
                return Err(
                    "prog-exchange requires --modules M0,M1[,M2[,M3]] unless --dry-run is set"
                        .into(),
                );
            }
        };
        let sizes_given = exch_sizes.is_some();
        let ecfg = prog_exchange::ProgExchangeConfig {
            mode: exch_mode,
            modules: mods,
            sizes: exch_sizes.unwrap_or_else(|| prog_exchange::DEFAULT_EXCHANGE_SIZES.to_vec()),
            steps: steps_opt.unwrap_or(prog_exchange::DEFAULT_STEPS),
            timeout_secs: timeout_s.unwrap_or(prog_exchange::DEFAULT_TIMEOUT_SECS),
            wait_armed: wait_armed_opt.unwrap_or(true),
            pace_us,
            dry_run,
            prog_sha: wtd_sha,
        };
        if collectives_mode {
            let mut cfg = ecfg;
            if steps_opt.is_none() {
                cfg.steps = prog_exchange::COLLECTIVES_DEFAULT_STEPS;
            }
            if !sizes_given {
                cfg.sizes = collective_pattern.default_sizes();
            }
            if check_images {
                prog_exchange::verify_reader_images(cfg.modules.len(), false)?;
                println!("DRY_RUN images=verified");
            }
            let code = scale.run_collectives(cfg, collective_pattern)?;
            return Ok(ExitCode::from(code));
        }
        if matches!(waiter,Some("tpc"|"dag-edma"|"mme"|"compact")) {
            let mut cfg = ecfg;
            if steps_opt.is_none() { cfg.steps = if pair {2} else {8}; }
            if !sizes_given { cfg.sizes = vec![4096, 14336, 57344]; }
            if check_images {
                prog_exchange::verify_reader_images(cfg.modules.len(),waiter==Some("compact"))?;
                println!("DRY_RUN images=verified");
            }
            let code = if chain {
                let defaults = prog_exchange::ChainOptions::default();
                if steps_opt.is_none() { cfg.steps = prog_exchange::CHAIN_DEFAULT_STEPS; }
                if !sizes_given { cfg.sizes = prog_exchange::CHAIN_DEFAULT_SIZES.to_vec(); }
                prog_exchange::run_chain(cfg, prog_exchange::ChainOptions {
                    mme: waiter == Some("mme"),
                    load,
                    launches: launches.unwrap_or(defaults.launches),
                    soak_secs: soak_secs.unwrap_or(defaults.soak_secs),
                })?
            } else if endurance {
                cfg.timeout_secs = timeout_s.unwrap_or(120);
                prog_exchange::run_endurance(cfg)?
            } else if let Some(mib) = arrival_mib {
                scale.run_arrival_trace(cfg,mib)?
            } else if trace_copy {
                scale.run_tpc_load_trace(cfg)?
            } else if exchange_waiter == Some("edma0") || print_report || device_span || steady_runs != 1 {
                let opts = prog_exchange::JoinedReportOptions {
                    print_report: print_report || device_span,
                    device_span,
                    steady_runs,
                };
                if exchange_waiter == Some("edma0") {
                    scale.run_edma_waiter(cfg,waiter.unwrap(),mme_plain,pair,load,opts)?
                } else {
                    scale.run_joined_exchange_reported(cfg,waiter.unwrap(),mme_plain,pair,load,opts)?
                }
            } else if waiter == Some("dag-edma") {
                scale.run_dag_edma_exchange(cfg,load)?
            } else if waiter == Some("compact") {
                scale.run_compact_exchange(cfg,!mme_plain,load)?
            } else if waiter == Some("mme") {
                scale.run_mme_exchange(cfg,!mme_plain,load)?
            } else {
                scale.run_tpc_exchange(cfg,pair,load)?
            };
            return Ok(ExitCode::from(code));
        }
        let outcome = if breakdown {prog_exchange::run_breakdown(ecfg)?}
            else {scale.run_prog_exchange(ecfg)?};
        return Ok(ExitCode::from(outcome.exit_code()));
    }
    if cmd == "order-stress" {
        let (sender_module, receiver_module) = match &modules {
            Some(m) if m.len() == 2 => (m[0], m[1]),
            None if dry_run => (0, 1),
            _ => {
                return Err(
                    "order-stress requires exactly 2 distinct modules (--modules M0,M1) unless --dry-run is set"
                        .into(),
                );
            }
        };
        let scfg = order_stress::OrderStressConfig {
            sender_module,
            receiver_module,
            run: stress_run,
            timeout_secs: timeout_s.unwrap_or(60),
            dry_run,
            stop_on_violation,
            wtd_sha,
        };
        let outcome = order_stress::run_order_stress(scfg)?;
        return Ok(ExitCode::from(outcome.exit_code()));
    }

    let mods = modules.ok_or("live commands require --modules M0[,M1[,M2[,M3]]]")?;
    let res = match cmd.as_str() {
        "single-card-check" => {
            if mods.len() != 1 {
                return Err("single-card-check requires exactly 1 module (--modules M)".into());
            }
            nic_wtd::run_single_card_check(mods[0], hw_mask, reps, with_monitor, sha)
        }
        "arc-selftest" => nic_wtd::run_arc_selftest(&mods, sha),
        "audit" => nic_wtd::run_audit(&mods, sha),
        "ping" => nic_wtd::run_ping(&mods, sha),
        "sweep" => nic_wtd::run_sweep(&mods, sha),
        "sram" => nic_wtd::run_sram(&mods, sha),
        "reduce" => nic_wtd::run_reduce(&mods, sha),
        "bench-raw-db" => {
            if mods.len() != 2 {
                return Err("bench-raw-db requires exactly 2 modules".into());
            }
            nic_wtd::run_bench_raw_db(mods[0], mods[1], sha)
        }
        "midstep" => nic_wtd::run_midstep(&mods, sha),
        "allgather" => collectives::run_allgather(&mods, sha),
        "alltoall" => collectives::run_alltoall(&mods, sha),
        "allreduce" => collectives::run_allreduce(&mods, sha),
        "midstep-allreduce" => collectives::run_midstep_allreduce(&mods, sha),
        "pcie-p2p-one" => collectives::run_pcie_p2p_mode(&mods, collectives::P2pMode::OneRead4K, sha),
        "pcie-p2p-read" => collectives::run_pcie_p2p_mode(&mods, collectives::P2pMode::ReadOnly, sha),
        "pcie-p2p-write" => collectives::run_pcie_p2p_mode(&mods, collectives::P2pMode::WriteOnly, sha),
        "pcie-p2p" => Err(
            "bare 'pcie-p2p' is disabled for staged safety; use explicit 'pcie-p2p-one', 'pcie-p2p-read', or 'pcie-p2p-write' with --modules EXP,IMP"
                .into(),
        ),
        "error-recovery" => nic_wtd::run_error_recovery(&mods, sha),
        "peer-timeout" => nic_wtd::run_peer_timeout(&mods, sha),
        "run-a" => {
            nic_wtd::run_audit(&mods, sha)?;
            nic_wtd::run_ping(&mods, sha)
        }
        "run-b" => {
            nic_wtd::run_sweep(&mods, sha)?;
            nic_wtd::run_sram(&mods, sha)?;
            nic_wtd::run_reduce(&mods, sha)?;
            if mods.len() == 2 {
                nic_wtd::run_bench_raw_db(mods[0], mods[1], sha)?;
            }
            nic_wtd::run_midstep(&mods, sha)?;
            nic_wtd::run_error_recovery(&mods, sha)?;
            nic_wtd::run_peer_timeout(&mods, sha)
        }
        "all" => {
            nic_wtd::run_audit(&mods, sha)?;
            nic_wtd::run_ping(&mods, sha)?;
            nic_wtd::run_sweep(&mods, sha)?;
            nic_wtd::run_sram(&mods, sha)?;
            nic_wtd::run_reduce(&mods, sha)?;
            nic_wtd::run_midstep(&mods, sha)?;
            nic_wtd::run_error_recovery(&mods, sha)?;
            nic_wtd::run_peer_timeout(&mods, sha)?;
            if mods.len() == 2 {
                nic_wtd::run_bench_raw_db(mods[0], mods[1], sha)?;
            }
            Ok(())
        }
        other => Err(format!("unknown command '{other}'").into()),
    };
    res.map(|()| ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("FAIL g2cf-net: {e}");
            ExitCode::FAILURE
        }
    }
}
