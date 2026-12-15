// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in qualification for the stock compute eDMA cluster in a resident DAG.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "edma/copies.rs"]
mod copies;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "edma/flights.rs"]
mod flights;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "edma/pipeline.rs"]
mod pipeline;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn parse_flights_flags(flags: &[&str]) -> Result<(bool, bool), &'static str> {
    let spin = flags.first() == Some(&"--spin");
    let reverse = match &flags[usize::from(spin)..] {
        [] => false,
        ["--reverse"] => true,
        _ => return Err("unexpected flights flags"),
    };
    Ok((spin, reverse))
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    let selective = args.first() != Some(&"--full-clear");
    println!("selective={selective}");
    match &args[usize::from(!selective)..] {
        ["--smoke"] => copies::run(true,selective),
        ["--copies"] => copies::run(false,selective),
        ["--flights"] => copies::flights(selective),
        ["--flights", path, flags @ ..] if !path.starts_with('-') => {
            let (spin, reverse) = parse_flights_flags(flags)?;
            flights::run(path, spin, reverse, selective)
        }
        ["--staging", path, uses, flags @ ..] if !path.starts_with('-') => {
            let (after, flags) = match flags {
                ["--after", n, rest @ ..] => (Some(n.parse()?), rest),
                other => (None, other),
            };
            let (spin, reverse) = parse_flights_flags(flags)?;
            pipeline::staging::run(path, uses.parse()?, after, spin, reverse, selective)
        }
        ["--residency",path,flags @ ..] => {
            let strict = flags.first()==Some(&"--strict");
            let flags=&flags[usize::from(strict)..];
            let spin = flags.first()==Some(&"--spin");
            let reverse=match &flags[usize::from(spin)..] {
                []=>false,
                ["--reverse"]=>true,
                _=>return Err("unexpected residency flags".into()),
            };
            pipeline::residency::run(path,strict,spin,reverse,selective)
        }
        ["--pipeline",path,flags @ ..] => {
            let (mode,flags)=match flags{
                ["--reports",rest @ ..] => (pipeline::Mode::Reports,rest),
                ["--sram-b",rest @ ..] => (pipeline::Mode::SramB,rest),
                _ => (pipeline::Mode::Stock,flags),
            };
            let retained = flags.first() == Some(&"--retained");
            if retained && mode==pipeline::Mode::Stock {
                return Err("--retained requires a Compact session".into());
            }
            let flags = &flags[usize::from(retained)..];
            let queues = flags.first() == Some(&"--queues");
            let (single,reverse)=match &flags[usize::from(queues)..] {
                [] => (false,false),
                ["--single"] => (true,false),
                ["--reverse"] => (false,true),
                _=>return Err("unexpected pipeline flags".into()),
            };
            pipeline::run(path,mode,retained,single,reverse,queues,selective)
        }
        _ => Err("usage: g2cf-dag-edma [--full-clear] --smoke | --copies | --flights [ADD.bin [--spin] [--reverse]] | --staging ADD.bin USES [--after DIRECT_USES] [--spin] [--reverse] | --residency ADD.bin [--strict] [--spin] [--reverse] | --pipeline ADD.bin [--reports|--sram-b] [--retained] [--queues] [--single|--reverse]".into()),
    }
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod cli_tests {
    use super::parse_flights_flags;

    #[test]
    fn flights_flag_parser_accepts_expected_combinations() {
        assert_eq!(parse_flights_flags(&[]), Ok((false, false)));
        assert_eq!(parse_flights_flags(&["--spin"]), Ok((true, false)));
        assert_eq!(parse_flights_flags(&["--reverse"]), Ok((false, true)));
        assert_eq!(
            parse_flights_flags(&["--spin", "--reverse"]),
            Ok((true, true))
        );
        assert!(parse_flights_flags(&["--reverse", "--spin"]).is_err());
        assert!(parse_flights_flags(&["--spin", "--spin"]).is_err());
        assert!(parse_flights_flags(&["--unknown"]).is_err());
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() {
    eprintln!("Direct-SCAL requires x86-64 Linux");
    std::process::exit(2);
}
