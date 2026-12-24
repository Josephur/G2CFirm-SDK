// SPDX-License-Identifier: MIT OR Apache-2.0
//! Guarded native FP32 batch checks. The default mode stays offline.
//! For mixed checks, build the pinned add text from tpc/fp32-add.c.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "dense_f32/arena.rs"]
mod arena;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "dense_f32/chain.rs"]
mod chain;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "dense_f32/live.rs"]
mod live;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "dense_f32/pages.rs"]
mod pages;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "dense_f32/panels.rs"]
mod panels;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "dense_f32/strict.rs"]
mod strict;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> panels::Result<()> {
    use g2cf_exec::runtime::dag::{DagConfig, DagSession};
    use std::io::Read;
    const USAGE: &str = "usage: dense_f32 [offline | pilot | full | forward | reverse | strict | strict-pilot | strict-forward | strict-reverse | {check-add | chain-pilot | chain | add-forward | add-reverse | pages} add.bin | arena add.bin MIB [--stock-sram] [--no-kernel | --planned | --choosing]]";
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mode = args.first().map(String::as_str).unwrap_or("offline");
    if mode == "arena" {
        return arena::main(&args[1..]);
    }
    let mut text = vec![];
    let add = match (mode, args.len()) {
        ("offline", 0 | 1) => {
            panels::offline()?;
            arena::offline()?;
            strict::offline()?;
            return chain::offline();
        }
        ("check-add" | "chain-pilot" | "chain" | "add-forward" | "add-reverse" | "pages", 2) => {
            std::fs::File::open(&args[1])?
                .take(g2cf_exec::tpc::KERNEL_BYTES + 1)
                .read_to_end(&mut text)?;
            let auth = chain::authenticate(&text)?;
            match mode {
                "check-add" => {
                    chain::offline()?;
                    return pages::offline(&auth);
                }
                "pages" => return pages::main(&auth),
                _ => {}
            }
            Some(auth)
        }
        ("strict" | "strict-pilot" | "strict-forward" | "strict-reverse", 1) => {
            return strict::main(mode);
        }
        ("pilot" | "full" | "forward" | "reverse", 1) => None,
        _ => return Err(USAGE.into()),
    };
    let mut s = DagSession::open(DagConfig {
        hbm_bytes: 128 << 20,
        shared_bytes: 64 << 20,
    })?;
    let result = match (mode, add.as_ref()) {
        ("chain-pilot" | "chain", Some(auth)) => {
            chain::run(&mut s, auth, mode == "chain-pilot", |_| Ok(()))
        }
        _ => live::run(&mut s, mode, add.as_ref(), |_| Ok(())),
    };
    s.close()?;
    result?;
    println!("PASS FP32 mode={mode}");
    Ok(())
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
