// SPDX-License-Identifier: MIT OR Apache-2.0
//! Explicit, exclusive graph qualification. No raw packets or kernel input.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use g2cf_exec::runtime::scheduler_graph::{Encoding, Trial, preflight, qualify};
    use g2cf_exec::tpc::Refresh;
    let args: Vec<_> = std::env::args().skip(1).collect();
    let trial = match args.as_slice() {
        [arg] if arg == "--offline" => return preflight(None),
        [arg] if arg == "--preflight" => return preflight(Some(Encoding::Graph)),
        [arg] if arg == "--legacy-preflight" => return preflight(Some(Encoding::Mixed)),
        [arg] if arg == "--audit" => Trial::Audit,
        [arg] if arg == "--stage" => Trial::Stage,
        [arg] if arg == "--single" => Trial::Single,
        [arg] if arg == "--edges" => Trial::Edges,
        [arg] if arg == "--wrap" => Trial::Wrap,
        [arg] if arg == "--stress" => Trial::Stress,
        [arg, tail @ ..] if tail.is_empty() || tail == ["--reverse"] => {
            let reverse = !tail.is_empty();
            let refresh = if arg.ends_with("-full") {
                Refresh::Full
            } else {
                Refresh::Resident
            };
            match arg.as_str() {
                "--bench" | "--bench-full" => Trial::Bench { reverse, refresh },
                "--ordered" => Trial::Ordered { reverse },
                "--legacy" | "--legacy-full" => Trial::Legacy { reverse, refresh },
                _ => return Err(USAGE.into()),
            }
        }
        _ => return Err(USAGE.into()),
    };
    qualify(trial)?;
    println!("PASS graph {trial:?}");
    Ok(())
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const USAGE: &str = "g2cf-sched-graph --offline|--preflight|--legacy-preflight|--audit|--stage|--single|--edges|--wrap|--stress or --bench|--bench-full|--ordered|--legacy|--legacy-full [--reverse]";

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() {
    eprintln!("the Stage 5 live graph owner requires x86-64 Linux");
    std::process::exit(2);
}
