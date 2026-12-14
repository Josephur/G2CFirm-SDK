// SPDX-License-Identifier: MIT OR Apache-2.0
//! Native mixed-precision TPC generation and optional live qualification.
use g2cf_exec::{
    kernel::Kernel,
    tpc::{
        KERNEL_BYTES,
        native::quant::{Operation, Plan},
    },
};
use g2cf_proto::crypto::sha384;
use std::{
    env, fs,
    io::{Read, Write},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const USAGE: &str = "g2cf-quant list|list-wide
g2cf-quant emit|check OP LANES UNROLL FILE
g2cf-quant audit|audit-wide|audit-dot
g2cf-quant smoke-wide|matrix-wide|smoke-dot|matrix-dot
g2cf-quant smoke|matrix [OP]
g2cf-quant bench-epilogue|bench-wide|bench-w4|bench-dot [--reverse]";

fn parse(name: &str) -> Result<Operation> {
    Operation::ALL
        .into_iter()
        .find(|op| op.name() == name)
        .ok_or_else(|| USAGE.into())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args[..] {
        [mode @ ("list" | "list-wide")] => {
            let plans: Vec<_> = if mode == "list" {
                Plan::supported().collect()
            } else {
                Plan::wide().collect()
            };
            for p in plans {
                println!(
                    "{} {} {} {:?}",
                    p.kernel.name(),
                    p.lanes,
                    p.unroll,
                    p.operands()
                );
            }
            return Ok(());
        }
        [mode @ ("emit" | "check"), op, lanes, unroll, path] => {
            let plan = Plan {
                kernel: parse(op)?,
                lanes: lanes.parse()?,
                unroll: unroll.parse()?,
            };
            let text = if mode == "emit" {
                plan.emit()?
            } else {
                let mut bytes = Vec::new();
                fs::File::open(path)?
                    .take(KERNEL_BYTES + 1)
                    .read_to_end(&mut bytes)?;
                bytes
            };
            let info = plan.verify(&text)?;
            plan.authenticate(Kernel::binary(&text)?)?;
            if mode == "emit" {
                fs::File::create_new(path)?.write_all(&text)?;
            }
            println!("{plan:?} {info:?}");
            for b in sha384(&text) {
                print!("{b:02x}");
            }
            println!("  {path}");
            return Ok(());
        }
        _ => {}
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use g2cf_exec::runtime::native_quant as run;
        match args[..] {
            ["audit"] => return run::audit(),
            ["audit-wide"] => return run::audit_wide(),
            ["audit-dot"] => return run::dot::audit(),
            ["smoke-dot"] => return run::dot::qualify(true),
            ["matrix-dot"] => return run::dot::qualify(false),
            ["bench-dot"] | ["bench-dot", "--reverse"] => return run::dot::bench(args.len() == 2),
            ["smoke-wide"] => return run::qualify_wide(true),
            ["matrix-wide"] => return run::qualify_wide(false),
            ["bench-wide"] | ["bench-wide", "--reverse"] => {
                return run::bench_wide(args.len() == 2);
            }
            ["smoke"] => return run::smoke(None),
            ["smoke", name] => return run::smoke(Some(parse(name)?)),
            ["matrix"] => return run::matrix(None),
            ["matrix", name] => return run::matrix(Some(parse(name)?)),
            ["bench-epilogue"] | ["bench-epilogue", "--reverse"] => {
                return run::bench_epilogue(args.len() == 2);
            }
            ["bench-w4"] | ["bench-w4", "--reverse"] => return run::bench_w4(args.len() == 2),
            _ => {}
        }
    }
    Err(USAGE.into())
}
