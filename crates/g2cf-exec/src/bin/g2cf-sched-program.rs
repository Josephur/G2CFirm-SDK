// SPDX-License-Identifier: MIT OR Apache-2.0
//! Explicit, opt-in V5 multi-operation autonomous scheduling qualification CLI.
//! Zero device access on `--offline` and `--preflight`.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use g2cf_exec::runtime::scheduler_program::{
        ProgramTrial, preflight, preflight_sram, qualify, qualify_dag, qualify_dag_long,
        qualify_h6, qualify_sram_banks, qualify_sram_probe, qualify_tpc_fixtures,
    };
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (args, h6) = match args.as_slice() {
        [mode, flag, path] if flag == "--h6" => (std::slice::from_ref(mode), Some(path)),
        args => (args, None),
    };
    let trial = match args {
        [arg, text, slice, flag, table] if arg == "--tpc-fixtures" && flag == "--h6" => {
            return qualify_tpc_fixtures(
                &std::fs::read(text)?,
                &std::fs::read(slice)?,
                &std::fs::read(table)?,
            );
        }
        [arg] if matches!(arg.as_str(), "--dag" | "--dag-retained") => {
            let data = h6.map(std::fs::read).transpose()?;
            return qualify_dag(data.as_deref(), arg == "--dag-retained");
        }
        [arg] if matches!(arg.as_str(), "--dag-long" | "--dag-retained-long") => {
            let data = h6.map(std::fs::read).transpose()?;
            return qualify_dag_long(data.as_deref(), arg == "--dag-retained-long");
        }
        [arg] if arg == "--offline" && h6.is_none() => return preflight(false),
        [arg] if arg == "--preflight" && h6.is_none() => return preflight(true),
        [arg] if arg == "--preflight-sram" && h6.is_none() => return preflight_sram(),
        [arg] if arg == "--sram-probe" && h6.is_none() => return qualify_sram_probe(),
        [arg] if arg == "--sram-banks" && h6.is_none() => return qualify_sram_banks(),
        [arg] if arg == "--audit" => ProgramTrial::Audit,
        [arg] if arg == "--tpc-probe" => ProgramTrial::TpcProbe,
        [arg] if arg == "--stock-probe" => ProgramTrial::StockProbe,
        [arg] if arg == "--single" => ProgramTrial::Single,
        [arg] if arg == "--stream-16" => ProgramTrial::Stream16,
        [arg] if arg == "--stream-64" => ProgramTrial::Stream64,
        [arg] if arg == "--stream-wrap" => ProgramTrial::StreamWrap,
        [arg] if arg == "--mixed-mme" => ProgramTrial::MixedMme,
        [arg] if arg == "--mixed-wrap" => ProgramTrial::MixedWrap,
        [arg] if arg == "--mixed-stress" => ProgramTrial::MixedStress,
        [arg] if arg == "--quantized" => ProgramTrial::Quantized,
        [arg] if arg == "--token-stream" => ProgramTrial::TokenStream,
        [arg] if arg == "--restage" => ProgramTrial::Restage,
        [arg] if arg == "--bench" => ProgramTrial::Bench,
        [arg] if arg == "--bench-direct" => ProgramTrial::BenchDirect,
        [arg] if arg == "--bench-serial" => ProgramTrial::BenchSerial,
        [arg] if arg == "--bench-long" => ProgramTrial::BenchLong,
        [arg] if arg == "--quota" => ProgramTrial::Quota,
        [arg] if arg == "--quota-stop" => ProgramTrial::QuotaStop,
        [arg] if arg == "--eos" => ProgramTrial::Eos,
        [arg] if arg == "--hbm-stop" => ProgramTrial::HbmStop,
        [arg] if arg == "--async-stop" => ProgramTrial::AsyncStop,
        _ => return Err(USAGE.into()),
    };
    match h6 {
        None => qualify(trial)?,
        Some(path) => qualify_h6(trial, &std::fs::read(path)?)?,
    }
    println!("PASS V5 program {trial:?}");
    Ok(())
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const USAGE: &str = "g2cf-sched-program --offline|--preflight|--audit|--tpc-probe|--stock-probe|--single|--stream-16|--stream-64|--stream-wrap|--async-stop|--eos|--hbm-stop|--quota|--quota-stop|--mixed-mme|--mixed-wrap|--mixed-stress|--token-stream|--quantized|--restage|--bench|--bench-direct|--bench-serial|--dag|--dag-retained|--bench-long|--dag-long|--dag-retained-long [--h6 FILE] | --preflight-sram|--sram-probe|--sram-banks | --tpc-fixtures BF16_SILU ROUTE_SLICE --h6 FILE";

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() {
    eprintln!("the Stage 5 V5 autonomous program owner requires x86-64 Linux");
    std::process::exit(2);
}
