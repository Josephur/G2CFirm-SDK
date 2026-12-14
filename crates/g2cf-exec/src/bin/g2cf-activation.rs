// SPDX-License-Identifier: MIT OR Apache-2.0
//! Packed BF16 per-channel scale and H6 SiLU qualification.
use g2cf_exec::tpc::native::quant::activation::Plan;
use std::{env, fs, io::Write};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const USAGE: &str = "g2cf-activation list
g2cf-activation emit scale-silu|scale-silu-mul LANES UNROLL FILE
g2cf-activation audit [H6]
g2cf-activation smoke silu|silu-mul H6
g2cf-activation matrix H6
g2cf-activation bench H6 [--reverse]";

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let args = args.iter().map(String::as_str).collect::<Vec<_>>();
    match args[..] {
        ["list"] => {
            for plan in Plan::supported() {
                let info = plan.verify(&plan.emit()?)?;
                println!("{} {info:?}", plan.name());
            }
            return Ok(());
        }
        ["emit", op, lanes, unroll, path] => {
            let gated = match op {
                "scale-silu" => false,
                "scale-silu-mul" => true,
                _ => return Err(USAGE.into()),
            };
            let plan = Plan {
                gated,
                lanes: lanes.parse()?,
                unroll: unroll.parse()?,
            };
            let text = plan.emit()?;
            let info = plan.verify(&text)?;
            fs::File::create_new(path)?.write_all(&text)?;
            println!("{} {info:?}", plan.name());
            return Ok(());
        }
        _ => {}
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use g2cf_exec::runtime::native_quant::activation;
        use std::path::Path;
        match args[..] {
            ["audit"] => return activation::audit(None),
            ["audit", h6] => return activation::audit(Some(Path::new(h6))),
            ["smoke", "silu", h6] => return activation::qualify(Path::new(h6), Some(false)),
            ["smoke", "silu-mul", h6] => return activation::qualify(Path::new(h6), Some(true)),
            ["matrix", h6] => return activation::qualify(Path::new(h6), None),
            ["bench", h6] | ["bench", h6, "--reverse"] => {
                return activation::bench(Path::new(h6), args.len() == 3);
            }
            _ => {}
        }
    }
    Err(USAGE.into())
}
