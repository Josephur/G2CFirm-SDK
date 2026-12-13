// SPDX-License-Identifier: MIT OR Apache-2.0
//! Native BF16 code generation and optional stock-firmware qualification.
use g2cf_exec::{
    kernel::Kernel,
    tpc::{
        KERNEL_BYTES,
        native::bf16::{Image, Operation, Plan},
    },
};
use g2cf_proto::crypto::sha384;
use std::{
    env, fs,
    io::{Read, Write},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const USAGE: &str = "g2cf-bf16 emit|check OP LANES UNROLL FILE [--interleaved]
g2cf-bf16 audit [CONTROLS]
g2cf-bf16 smoke OP [H6]
g2cf-bf16 matrix H6
g2cf-bf16 bench H6 CONTROLS [--reverse]
g2cf-bf16 audit-interleaved H6 CONTROLS
g2cf-bf16 smoke-interleaved H6
g2cf-bf16 bench-interleaved H6 CONTROLS [--reverse]
OP = sum | sum-squares | rmsnorm | silu | silu-mul
--interleaved requires silu-mul 128 4";

fn parse(op: &str) -> Result<Operation> {
    Ok(match op {
        "sum" => Operation::Sum,
        "sum-squares" => Operation::SumSquares,
        "rmsnorm" => Operation::RmsNorm,
        "silu" => Operation::Silu,
        "silu-mul" => Operation::SiluMul,
        _ => return Err(USAGE.into()),
    })
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    if let [
        mode @ ("emit" | "check"),
        op,
        lanes,
        unroll,
        path,
        ref options @ ..,
    ] = args[..]
    {
        let plan = Plan {
            kernel: parse(op)?,
            lanes: lanes.parse()?,
            unroll: unroll.parse()?,
        };
        let image = match options {
            [] => Image::Standard(plan),
            ["--interleaved"] if plan == Image::InterleavedSiluMul4.plan() => {
                Image::InterleavedSiluMul4
            }
            _ => return Err(USAGE.into()),
        };
        let text = if mode == "emit" {
            image.emit()?
        } else {
            let mut bytes = Vec::new();
            fs::File::open(path)?
                .take(KERNEL_BYTES + 1)
                .read_to_end(&mut bytes)?;
            bytes
        };
        let info = image.verify(&text)?;
        image.authenticate(Kernel::binary(&text)?)?;
        if mode == "emit" {
            fs::File::create_new(path)?.write_all(&text)?;
        }
        if image == Image::InterleavedSiluMul4 {
            print!("{image:?} ");
        }
        println!("{plan:?} {info:?}");
        for byte in sha384(&text) {
            print!("{byte:02x}");
        }
        println!("  {path}");
        return Ok(());
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use g2cf_exec::runtime::native_bf16 as run;
        use std::path::Path;
        match args[..] {
            ["audit"] => return run::audit(None),
            ["audit", files] => return run::audit(Some(Path::new(files))),
            ["smoke", op] => return run::smoke(parse(op)?, None),
            ["smoke", op, h6] => return run::smoke(parse(op)?, Some(Path::new(h6))),
            ["matrix", h6] => return run::matrix(Path::new(h6)),
            ["bench", h6, files] | ["bench", h6, files, "--reverse"] => {
                return run::benchmark(Path::new(h6), Path::new(files), args.len() == 4);
            }
            ["audit-interleaved", h6, files] => {
                return run::audit_interleaved(Path::new(h6), Path::new(files));
            }
            ["smoke-interleaved", h6] => return run::smoke_interleaved(Path::new(h6)),
            ["bench-interleaved", h6, files] | ["bench-interleaved", h6, files, "--reverse"] => {
                return run::benchmark_interleaved(
                    Path::new(h6),
                    Path::new(files),
                    args.len() == 4,
                );
            }
            _ => (),
        }
    }
    Err(USAGE.into())
}
