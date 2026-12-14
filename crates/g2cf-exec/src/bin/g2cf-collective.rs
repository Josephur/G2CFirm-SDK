// SPDX-License-Identifier: MIT OR Apache-2.0
//! Explicit opt-in SCAL group qualification with stock NICs and no peer traffic.
#[path = "collective/exchange.rs"]
mod exchange;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args().skip(1).eq(["exchange-audit"]) {
        return exchange::offline();
    }
    live()
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn live() -> Result<(), Box<dyn std::error::Error>> {
    use g2cf_exec::runtime::collective::{Profile, Trial};

    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let arg = args.iter().map(String::as_str).collect::<Vec<_>>();
    let Some((mode, flags)) = arg.split_first() else {
        return Err(USAGE.into());
    };
    let profile = match flags {
        ["--local"] => Profile::StockNetwork,
        [] => Profile::Collective { copy: false },
        ["--copy"] => Profile::Collective { copy: true },
        ["--all"] => Profile::StockNic { copy: false },
        ["--all", "--copy"] => Profile::StockNic { copy: true },
        _ => return Err(USAGE.into()),
    };
    match *mode {
        "--exchange-single" | "--exchange-sweep" | "--exchange-limit" => {
            exchange::live(profile, mode)?
        }
        "--preflight" => profile.preflight()?,
        "--boot" => profile.boot()?,
        "--audit" => profile.run(Trial::Audit)?,
        "--single" => profile.run(Trial::Single)?,
        "--sweep" => profile.run(Trial::Sweep)?,
        _ => return Err(USAGE.into()),
    }
    println!("PASS {profile:?} {mode}");
    Ok(())
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const USAGE: &str = "usage: g2cf-collective {--preflight|--boot|--audit|--single|--sweep} [--local | [--all] [--copy]]\n       g2cf-collective exchange-audit\n       g2cf-collective {--exchange-single|--exchange-sweep|--exchange-limit} [--all] --copy";

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn live() -> Result<(), Box<dyn std::error::Error>> {
    eprintln!("SCAL qualification requires x86-64 Linux");
    std::process::exit(2)
}
