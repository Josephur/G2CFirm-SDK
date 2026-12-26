// SPDX-License-Identifier: MIT OR Apache-2.0
//! Ordered two-bank SRAM reuse inside one mixed-pipeline program holding
//! Compact MME trains, compared against separate write-once programs and one
//! write-once HBM program.
//!
//! Offline by default (`offline` mode never opens a device). Live modes
//! (`check`, `time`) require an exclusive lease and the `compact-sram-b`
//! MME ARC override (`mme-sram.json` + `eng_g2cf_mme.bin` with
//! `CAP_COMPACT_SRAM_B`).
//!
//! Exit codes:
//!   0  pass
//!   1  usage, argument, or preflight/configuration error
//!   2  correctness, guard, counter, or device execution failure
//!   3  self-enforced wall-clock time limit exceeded (queues drained cleanly)

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "mixed_bank_reuse/live.rs"]
mod live;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "mixed_bank_reuse/work.rs"]
mod work;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> std::process::ExitCode {
    use std::process::ExitCode;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cfg = match work::Cli::parse(&args) {
        Ok(Some(cfg)) => cfg,
        Ok(None) => {
            work::print_usage();
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("error: {e}");
            work::print_usage();
            return ExitCode::from(1);
        }
    };

    let outcome = match cfg.mode {
        work::Mode::Offline => work::offline(&cfg).map_err(|e| (2u8, e)),
        work::Mode::Preflight => live::preflight().map_err(|e| (1u8, e)),
        work::Mode::Check => live::check(&cfg),
        work::Mode::Time => live::time(&cfg),
    };

    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err((code, msg)) => {
            eprintln!("FAIL (exit {code}): {msg}");
            ExitCode::from(code)
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> std::process::ExitCode {
    eprintln!("mixed_bank_reuse targets x86-64 Linux");
    std::process::ExitCode::from(1)
}
